"""
main_ntu_dualmask.py — Skeleton JEPA with Dual Mask on NTU60
-------------------------------------------------------------
Two complementary masking strategies applied simultaneously:

  1. Temporal mask (causal):
     context encoder sees only first n_ctx frames
     target encoder sees all frames, predict second half latent

  2. Spatial mask (random joints, Method A):
     randomly zero out k joints in context frames
     context encoder sees partial joints
     target encoder sees complete skeleton
     forces encoder to infer missing joint info from context

The combination makes the prediction task harder and richer,
pushing the encoder to learn both temporal dynamics AND
spatial joint dependencies.

Run:
    python main_ntu_dualmask.py --config config_ntu.yaml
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

from dataloader_ntu import build_ntu_dataloader
from models.skeleton_vit import SkeletonViT, TransformerBlock


# ──────────────────────────────────────────────────────────────
# Predictor (same as before)
# ──────────────────────────────────────────────────────────────
class SkeletonPredictor(nn.Module):
    def __init__(self, d_model=256, pred_dim=128, nhead=4, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(d_model, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.blocks     = nn.ModuleList([
            TransformerBlock(pred_dim, nhead, mlp_ratio=2.0)
            for _ in range(num_layers)
        ])
        self.norm        = nn.LayerNorm(pred_dim)
        self.output_proj = nn.Linear(pred_dim, d_model)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, context, n_pred):
        B = context.size(0)
        x = self.input_proj(context)
        x = torch.cat([x, self.mask_token.expand(B, n_pred, -1)], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.output_proj(self.norm(x)[:, -n_pred:])


# ──────────────────────────────────────────────────────────────
# Spatial mask (Method A)
# Randomly zero out k joints in (B, T, 75) tensor
# Each joint occupies 3 consecutive dims: joint j → dims [j*3 : j*3+3]
# ──────────────────────────────────────────────────────────────
def apply_joint_mask(motion, n_joints=25, mask_ratio=0.3):
    """
    motion     : (B, T, 75)  normalised skeleton
    mask_ratio : fraction of joints to zero out (default 0.3 = 7-8 joints)

    Returns:
        masked_motion : (B, T, 75)  with some joints zeroed
        masked_joints : list of joint indices that were zeroed
    """
    n_mask = max(1, int(n_joints * mask_ratio))
    # same mask for all samples in batch (simpler, works well in practice)
    masked_joints = random.sample(range(n_joints), n_mask)

    masked_motion = motion.clone()
    for j in masked_joints:
        masked_motion[:, :, j * 3 : j * 3 + 3] = 0.0

    return masked_motion, masked_joints


# ──────────────────────────────────────────────────────────────
# Full JEPA model with dual mask
# ──────────────────────────────────────────────────────────────
class SkeletonJEPA(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        c = model_cfg
        self.patch_size      = c["patch_size"]
        self.mask_ratio      = c["mask_ratio"]        # temporal mask ratio
        self.joint_mask_ratio= c.get("joint_mask_ratio", 0.3)  # spatial
        self.ema_momentum    = c["ema_momentum"]
        self.reg_weight      = c["reg_weight"]
        self.n_joints        = c.get("n_joints", 25)

        self.encoder = SkeletonViT(
            input_dim  = c["input_dim"],
            patch_size = c["patch_size"],
            d_model    = c["d_model"],
            nhead      = c["nhead"],
            num_layers = c["enc_layers"],
            dropout    = c.get("dropout", 0.1),
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.predictor = SkeletonPredictor(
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

    def forward(self, motion):
        """
        motion : (B, T, 75)  complete skeleton sequence

        Dual mask applied:
          1. temporal: encoder sees only first n_ctx frames
          2. spatial:  some joints zeroed in context frames
        Target encoder always sees complete unmasked sequence.
        """
        B, T, D = motion.shape
        N     = T // self.patch_size
        n_ctx = max(1, N - max(1, int(N * self.mask_ratio)))

        # ── Spatial mask (on context frames only) ─────────────
        motion_ctx = motion[:, :n_ctx * self.patch_size]   # (B, n_ctx_frames, 75)
        motion_ctx_masked, masked_joints = apply_joint_mask(
            motion_ctx,
            n_joints   = self.n_joints,
            mask_ratio = self.joint_mask_ratio,
        )

        # ── Context encoder: temporal + spatial masked ─────────
        ctx_latent = self.encoder(motion_ctx_masked)        # (B, n_ctx, d_model)

        # ── Target encoder: complete unmasked sequence ─────────
        with torch.no_grad():
            all_latent = self.target_encoder(motion)
            tgt_latent = all_latent[:, n_ctx:]              # (B, n_tgt, d_model)

        pred_latent = self.predictor(ctx_latent, tgt_latent.shape[1])

        pred_loss = F.smooth_l1_loss(pred_latent, tgt_latent)

        # Gaussian reg (anti-collapse)
        flat     = tgt_latent.reshape(-1, tgt_latent.shape[-1])
        mean     = flat.mean(dim=0)
        var      = flat.var(dim=0, unbiased=False)
        reg_loss = (mean.pow(2) + (var - 1).pow(2)).mean()

        loss = pred_loss + self.reg_weight * reg_loss
        return {
            "loss"         : loss,
            "pred_loss"    : pred_loss,
            "reg_loss"     : reg_loss,
            "n_masked_joints": len(masked_joints),
        }


# ──────────────────────────────────────────────────────────────
# Linear probe (standard protocol: SGD, cosine decay)
# ──────────────────────────────────────────────────────────────
@torch.no_grad()
def extract_features(encoder, loader, device, max_batches=200):
    encoder.eval()
    feats, labels = [], []
    for i, batch in enumerate(loader):
        if i >= max_batches: break
        motion = batch["motion"].to(device)
        feat   = encoder(motion).mean(dim=1).cpu()
        feats.append(feat)
        labels.extend(batch["label"].tolist())
    return torch.cat(feats), torch.tensor(labels)


def linear_probe(encoder, train_loader, val_loader, device,
                 d_model, num_classes=60, epochs=10):
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    head = nn.Linear(d_model, num_classes).to(device)
    opt  = torch.optim.SGD(head.parameters(), lr=0.1, momentum=0.9)
    sch  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = 0.0

    for epoch in range(epochs):
        head.train()
        for batch in train_loader:
            motion = batch["motion"].to(device)
            labels = batch["label"].to(device)
            with torch.no_grad():
                feat = encoder(motion).mean(dim=1)
            loss = F.cross_entropy(head(feat), labels)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()

        head.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                motion = batch["motion"].to(device)
                labels = batch["label"].to(device)
                feat   = encoder(motion).mean(dim=1)
                correct += (head(feat).argmax(-1) == labels).sum().item()
                total   += labels.size(0)
        acc  = 100.0 * correct / total
        best = max(best, acc)
        print(f"    probe epoch {epoch:3d}  val_acc={acc:.1f}%")

    return best


# ──────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────
def get_cosine_schedule(optimizer, warmup_steps, total_steps, min_lr=1e-6):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr + 0.5 * (1 - min_lr) * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def flat_config(cfg, prefix=""):
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict): out.update(flat_config(v, key))
        else: out[key] = v
    return out


def save_checkpoint(model, optimizer, scheduler, epoch, loss, path):
    torch.save({
        "epoch": epoch, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "loss": loss,
    }, path)
    print(f"  checkpoint -> {path}")


# ──────────────────────────────────────────────────────────────
# Train / Val
# ──────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, device, epoch):
    model.train()
    total_loss = total_pred = total_reg = 0.0
    n_batches  = len(loader)

    for i, batch in enumerate(loader):
        motion = batch["motion"].to(device)
        out    = model(motion)

        optimizer.zero_grad()
        out["loss"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        model.update_target_encoder()

        total_loss += out["loss"].item()
        total_pred += out["pred_loss"].item()
        total_reg  += out["reg_loss"].item()

        if i % 100 == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"  epoch {epoch:3d}  step {i:5d}/{n_batches}  "
                  f"loss={out['loss'].item():.4f}  "
                  f"pred={out['pred_loss'].item():.4f}  "
                  f"reg={out['reg_loss'].item():.4f}  "
                  f"masked_joints={out['n_masked_joints']}  "
                  f"lr={lr:.2e}")
            wandb.log({
                "train/loss"          : out["loss"].item(),
                "train/pred_loss"     : out["pred_loss"].item(),
                "train/reg_loss"      : out["reg_loss"].item(),
                "train/masked_joints" : out["n_masked_joints"],
                "train/lr"            : lr,
            }, step=epoch * n_batches + i)

    avg = total_loss / n_batches
    wandb.log({"train/epoch_loss": avg, "epoch": epoch})
    return avg


@torch.no_grad()
def validate(model, loader, device, epoch):
    model.eval()
    total_loss = total_pred = total_reg = 0.0

    for batch in loader:
        motion = batch["motion"].to(device)
        out    = model(motion)
        total_loss += out["loss"].item()
        total_pred += out["pred_loss"].item()
        total_reg  += out["reg_loss"].item()

    n        = len(loader)
    avg_loss = total_loss / n
    print(f"  [val] epoch {epoch}  "
          f"loss={avg_loss:.4f}  "
          f"pred={total_pred/n:.4f}  "
          f"reg={total_reg/n:.4f}")
    wandb.log({
        "val/loss"     : avg_loss,
        "val/pred_loss": total_pred / n,
        "val/reg_loss" : total_reg  / n,
        "epoch"        : epoch,
    })
    return avg_loss


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config_ntu.yaml")
    return p.parse_args()


def main():
    args  = get_args()
    cfg   = yaml.safe_load(open(args.config))
    d_cfg = cfg["data"]
    m_cfg = cfg["model"]
    t_cfg = cfg["train"]
    l_cfg = cfg["log"]

    random.seed(t_cfg["seed"]); np.random.seed(t_cfg["seed"])
    torch.manual_seed(t_cfg["seed"])

    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else "cpu"
    )
    print(f"device : {device}")

    out_dir = Path(l_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if l_cfg.get("wandb_offline"):
        os.environ["WANDB_MODE"] = "offline"
    wandb.init(project=l_cfg["wandb_project"],
               name=l_cfg.get("wandb_run", "dualmask"),
               config=flat_config(cfg), dir=str(out_dir))

    train_loader, mean, std, input_dim = build_ntu_dataloader(
        npz_path    = d_cfg["npz_path"],
        split       = "train",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["stride"],
        batch_size  = t_cfg["batch_size"],
        num_workers = d_cfg["num_workers"],
    )
    val_loader, _, _, _ = build_ntu_dataloader(
        npz_path    = d_cfg["npz_path"],
        split       = "test",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],
        batch_size  = t_cfg["batch_size"],
        num_workers = d_cfg["num_workers"],
    )

    assert m_cfg["input_dim"] == input_dim, \
        f"config input_dim={m_cfg['input_dim']} but data is {input_dim}"

    print(f"\ndual mask settings:")
    print(f"  temporal mask ratio : {m_cfg['mask_ratio']}  "
          f"(predict last {int(m_cfg['mask_ratio']*100)}% of frames)")
    print(f"  spatial  mask ratio : {m_cfg.get('joint_mask_ratio', 0.3)}  "
          f"(zero {int(m_cfg.get('joint_mask_ratio',0.3)*25)} of 25 joints)\n")

    model = SkeletonJEPA(m_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params : {n_params/1e6:.1f}M")
    wandb.summary["params_M"] = round(n_params/1e6, 1)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"], betas=(0.9, 0.95),
    )
    total_steps  = t_cfg["epochs"] * len(train_loader)
    warmup_steps = t_cfg["warmup_epochs"] * len(train_loader)
    scheduler    = get_cosine_schedule(optimizer, warmup_steps, total_steps)

    start_epoch = 0
    best_val    = float("inf")
    if l_cfg.get("resume") and Path(l_cfg["resume"]).exists():
        ckpt = torch.load(l_cfg["resume"], map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_val    = ckpt["loss"]
        print(f"  resumed from {l_cfg['resume']}  epoch={ckpt['epoch']}")

    print(f"training {t_cfg['epochs']} epochs ...\n")

    for epoch in range(start_epoch, t_cfg["epochs"]):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, epoch
        )

        if epoch % t_cfg["val_every"] == 0 or epoch == t_cfg["epochs"] - 1:
            val_loss = validate(model, val_loader, device, epoch)

            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(model, optimizer, scheduler, epoch, val_loss,
                                out_dir / "best_dualmask.pt")

        if (epoch + 1) % t_cfg.get("probe_every", 10) == 0:
            print(f"\n  linear probe @ epoch {epoch} ...")
            acc = linear_probe(
                model.encoder, train_loader, val_loader, device,
                d_model=m_cfg["d_model"], num_classes=60, epochs=5,
            )
            print(f"  linear probe acc = {acc:.1f}%\n")
            wandb.log({"probe/val_acc": acc, "epoch": epoch})

        if (epoch + 1) % 10 == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, train_loss,
                            out_dir / f"dualmask_epoch_{epoch:03d}.pt")

    wandb.summary["best_val_loss"] = best_val
    wandb.finish()
    print(f"\ndone.  best val loss = {best_val:.4f}")


if __name__ == "__main__":
    main()