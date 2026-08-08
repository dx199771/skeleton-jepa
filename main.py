"""
main.py — Skeleton JEPA Training Script
-----------------------------------------
Config is loaded from a YAML file (config.yaml).
All hyperparameters live there; main.py only wires things together.

Run:
    python main.py                          # uses config.yaml by default
    python main.py --config config.yaml
    python main.py --config config.yaml --override train.lr=3e-4
"""

import argparse
import copy
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import wandb

from dataloader import build_dataloader
from models.skeleton_vit import SkeletonViT, TransformerBlock


# ──────────────────────────────────────────────────────────────
# Config helpers
# ──────────────────────────────────────────────────────────────
def load_config(path: str) -> dict:
    """Load YAML config and return as a nested dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict, overrides) -> dict:
    """
    Apply dotted key=value overrides from the command line.
    Example: --override train.lr=3e-4  model.d_model=256
    """
    for item in overrides or []:
        key_path, _, value = item.partition("=")
        keys  = key_path.strip().split(".")
        node  = cfg
        for k in keys[:-1]:
            node = node[k]
        # cast to float/int/bool if possible
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() in ("true", "false"):
                    value = value.lower() == "true"
        node[keys[-1]] = value
    return cfg


def flat_config(cfg: dict, prefix: str = "") -> dict:
    """Flatten nested config dict for W&B logging."""
    out = {}
    for k, v in cfg.items():
        full_key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flat_config(v, full_key))
        else:
            out[full_key] = v
    return out


# ──────────────────────────────────────────────────────────────
# 1. Action encoder
# ──────────────────────────────────────────────────────────────
ACTION_KEYWORDS = [
    "walk", "run", "jump", "turn", "sit", "stand", "kick",
    "punch", "wave", "dance", "climb", "bend", "stretch",
    "throw", "catch", "lift", "carry", "push", "pull", "other",
]

def text_to_action_id(text: str) -> int:
    text_lower = text.lower()
    for i, kw in enumerate(ACTION_KEYWORDS):
        if kw in text_lower:
            return i
    return len(ACTION_KEYWORDS) - 1


class ActionEncoder(nn.Module):
    """
    Learned embedding over action keyword ids.
    Input : (B,)         int64
    Output: (B, 1, d_model)
    """
    def __init__(self, num_actions: int, d_model: int):
        super().__init__()
        self.embed = nn.Embedding(num_actions, d_model)
        nn.init.trunc_normal_(self.embed.weight, std=0.02)

    def forward(self, action_ids):
        return self.embed(action_ids).unsqueeze(1)


# ──────────────────────────────────────────────────────────────
# 2. JEPA Predictor
# ──────────────────────────────────────────────────────────────
class SkeletonPredictor(nn.Module):
    """
    context (B, N_ctx, d_model) + action (B, 1, d_model)
    -> predicted target latent (B, n_pred, d_model)
    """
    def __init__(self, d_model=512, pred_dim=256, nhead=4, num_layers=4):
        super().__init__()
        self.input_proj  = nn.Linear(d_model, pred_dim)
        self.mask_token  = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.blocks      = nn.ModuleList([
            TransformerBlock(pred_dim, nhead, mlp_ratio=2.0)
            for _ in range(num_layers)
        ])
        self.norm        = nn.LayerNorm(pred_dim)
        self.output_proj = nn.Linear(pred_dim, d_model)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, context, action, n_pred):
        B  = context.size(0)
        x  = self.input_proj(torch.cat([context, action], dim=1))
        x  = torch.cat([x, self.mask_token.expand(B, n_pred, -1)], dim=1)
        for block in self.blocks:
            x = block(x)
        pred = self.norm(x)[:, -n_pred:]
        return self.output_proj(pred)


# ──────────────────────────────────────────────────────────────
# 3. Full JEPA model
# ──────────────────────────────────────────────────────────────
class SkeletonJEPA(nn.Module):
    def __init__(self, model_cfg: dict):
        super().__init__()
        c = model_cfg
        self.patch_size   = c["patch_size"]
        self.mask_ratio   = c["mask_ratio"]
        self.ema_momentum = c["ema_momentum"]
        self.reg_weight   = c["reg_weight"]

        self.encoder = SkeletonViT(
            input_dim  = c["input_dim"],
            patch_size = c["patch_size"],
            d_model    = c["d_model"],
            nhead      = c["nhead"],
            num_layers = c["enc_layers"],
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.action_encoder = ActionEncoder(len(ACTION_KEYWORDS), c["d_model"])
        self.predictor      = SkeletonPredictor(
            d_model    = c["d_model"],
            pred_dim   = c["pred_dim"],
            nhead      = max(1, c["nhead"] // 2),
            num_layers = c["pred_layers"],
        )

    @torch.no_grad()
    def update_target_encoder(self):
        m = self.ema_momentum
        for p_c, p_t in zip(self.encoder.parameters(),
                             self.target_encoder.parameters()):
            p_t.data.mul_(m).add_(p_c.data, alpha=1.0 - m)

    def _split_tokens(self, N):
        # causal split: context = first half, target = second half
        # encoder never sees future frames
        n_ctx   = max(1, N - max(1, int(N * self.mask_ratio)))
        ctx_idx = torch.arange(0, n_ctx)
        tgt_idx = torch.arange(n_ctx, N)
        return ctx_idx, tgt_idx

    def forward(self, motion, action_ids):
        # motion: (B, T, D)  D=263 for feat263, D=66 for joints3d
        T = motion.shape[1]
        N = T // self.patch_size
        ctx_idx, tgt_idx = self._split_tokens(N)
        n_ctx = len(ctx_idx)

        # context encoder: only sees first n_ctx frames (mask BEFORE encoder)
        motion_ctx = motion[:, :n_ctx * self.patch_size]
        ctx_latent = self.encoder(motion_ctx)               # (B, n_ctx, d_model)

        # target encoder: sees all frames (no grad)
        with torch.no_grad():
            all_latent = self.target_encoder(motion)
            tgt_latent = all_latent[:, tgt_idx]            # (B, n_tgt, d_model)

        action_emb  = self.action_encoder(action_ids)
        pred_latent = self.predictor(ctx_latent, action_emb, len(tgt_idx))

        # prediction loss
        pred_loss = F.smooth_l1_loss(pred_latent, tgt_latent)

        # gaussian reg (anti-collapse)
        flat     = tgt_latent.reshape(-1, tgt_latent.shape[-1])
        mean     = flat.mean(dim=0)
        var      = flat.var(dim=0, unbiased=False)
        reg_loss = (mean.pow(2) + (var - 1).pow(2)).mean()

        loss = pred_loss + self.reg_weight * reg_loss
        return {
            "loss"      : loss,
            "pred_loss" : pred_loss,
            "reg_loss"  : reg_loss,
        }


# ──────────────────────────────────────────────────────────────
# 4. Utilities
# ──────────────────────────────────────────────────────────────
def get_cosine_schedule(optimizer, warmup_steps, total_steps, min_lr=1e-6):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr + 0.5 * (1.0 - min_lr) * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def texts_to_action_ids(texts, device):
    ids = [text_to_action_id(t) for t in texts]
    return torch.tensor(ids, dtype=torch.long, device=device)


def save_checkpoint(model, optimizer, scheduler, epoch, loss, path):
    torch.save({
        "epoch": epoch, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "loss": loss,
    }, path)
    print(f"  checkpoint -> {path}")


def load_checkpoint(model, optimizer, scheduler, path, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    print(f"  resumed from {path}  (epoch {ckpt['epoch']})")
    return ckpt["epoch"], ckpt["loss"]


# ──────────────────────────────────────────────────────────────
# 5. Train / Val loops
# ──────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, device, epoch):
    model.train()
    total_loss = total_pred = total_reg = 0.0
    n_batches  = len(loader)

    for i, batch in enumerate(loader):
        motion     = batch["motion"].to(device)
        action_ids = texts_to_action_ids(batch["texts"], device)

        out = model(motion, action_ids)

        optimizer.zero_grad()
        out["loss"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        model.update_target_encoder()

        loss_val = out["loss"].item()
        pred_val = out["pred_loss"].item()
        reg_val  = out["reg_loss"].item()
        total_loss += loss_val
        total_pred += pred_val
        total_reg  += reg_val

        global_step = epoch * n_batches + i
        if i % 50 == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"  epoch {epoch:3d}  step {i:5d}/{n_batches}  "
                  f"loss={loss_val:.4f}  pred={pred_val:.4f}  "
                  f"reg={reg_val:.4f}  lr={lr:.2e}")
            wandb.log({
                "train/loss"     : loss_val,
                "train/pred_loss": out["pred_loss"].item(),
                "train/reg_loss" : reg_val,
                "train/lr"       : lr,
            }, step=global_step)

    wandb.log({
        "train/epoch_loss"     : total_loss / n_batches,
        "train/epoch_pred_loss": total_pred / n_batches,
        "train/epoch_reg_loss" : total_reg  / n_batches,
        "epoch"                : epoch,
    }, step=epoch * n_batches)

    return total_loss / n_batches


@torch.no_grad()
def validate(model, loader, device, epoch):
    model.eval()
    total_loss = total_pred = total_reg = 0.0

    for batch in loader:
        motion     = batch["motion"].to(device)
        action_ids = texts_to_action_ids(batch["texts"], device)
        out        = model(motion, action_ids)
        total_loss += out["loss"].item()
        total_pred += out["pred_loss"].item()
        total_reg  += out["reg_loss"].item()

    n        = len(loader)
    avg_loss = total_loss / n
    print(f"  [val] epoch {epoch}  loss={avg_loss:.4f}")
    wandb.log({
        "val/loss"     : avg_loss,
        "val/pred_loss": total_pred / n,
        "val/reg_loss" : total_reg  / n,
        "epoch"        : epoch,
    })
    return avg_loss


# ──────────────────────────────────────────────────────────────
# 6. Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",   type=str, default="config.yaml",
                   help="Path to YAML config file")
    p.add_argument("--override", type=str, nargs="*",
                   help="Dotted key=value overrides, e.g. train.lr=3e-4")
    return p.parse_args()


def main():
    args = get_args()

    # load config
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args.override)

    d_cfg   = cfg["data"]
    m_cfg   = cfg["model"]
    t_cfg   = cfg["train"]
    l_cfg   = cfg["log"]

    # reproducibility
    random.seed(t_cfg["seed"])
    np.random.seed(t_cfg["seed"])
    torch.manual_seed(t_cfg["seed"])

    # device
    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"device : {device}")

    # output dir
    out_dir = Path(l_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # W&B
    if l_cfg.get("wandb_offline"):
        os.environ["WANDB_MODE"] = "offline"

    wandb.init(
        project = l_cfg["wandb_project"],
        name    = l_cfg.get("wandb_run"),
        config  = flat_config(cfg),     # logs every param from config.yaml
        dir     = str(out_dir),
    )

    # data
    train_loader = build_dataloader(
        data_root   = d_cfg["data_root"],
        split       = "train",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["stride"],
        batch_size  = t_cfg["batch_size"],
        num_workers = d_cfg["num_workers"],
        input_type  = d_cfg.get("input_type", "feat263"),
    )
    val_loader = build_dataloader(
        data_root   = d_cfg["data_root"],
        split       = "val",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],
        batch_size  = t_cfg["batch_size"],
        num_workers = d_cfg["num_workers"],
        input_type  = d_cfg.get("input_type", "feat263"),
    )

    # model
    model = SkeletonJEPA(m_cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params : {n_params / 1e6:.1f}M")
    wandb.summary["trainable_params_M"] = round(n_params / 1e6, 1)
    wandb.watch(model, log="gradients", log_freq=100)

    # optimiser
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"], betas=(0.9, 0.95),
    )
    total_steps  = t_cfg["epochs"] * len(train_loader)
    warmup_steps = t_cfg["warmup_epochs"] * len(train_loader)
    scheduler    = get_cosine_schedule(optimizer, warmup_steps, total_steps)

    # resume
    start_epoch = 0
    best_val    = float("inf")
    if l_cfg.get("resume"):
        start_epoch, _ = load_checkpoint(
            model, optimizer, scheduler, l_cfg["resume"], device
        )
        start_epoch += 1

    # training loop
    print(f"\ntraining for {t_cfg['epochs']} epochs ...\n")
    for epoch in range(start_epoch, t_cfg["epochs"]):

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, epoch
        )

        if epoch % t_cfg["val_every"] == 0 or epoch == t_cfg["epochs"] - 1:
            val_loss = validate(model, val_loader, device, epoch)

            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    model, optimizer, scheduler, epoch, val_loss,
                    out_dir / "best.pt"
                )
                artifact = wandb.Artifact("skeleton-jepa-best", type="model")
                artifact.add_file(str(out_dir / "best.pt"))
                wandb.log_artifact(artifact)

        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, train_loss,
                out_dir / f"epoch_{epoch:03d}.pt"
            )

    wandb.summary["best_val_loss"] = best_val
    wandb.finish()
    print(f"\ndone.  best val loss = {best_val:.4f}")


if __name__ == "__main__":
    main()