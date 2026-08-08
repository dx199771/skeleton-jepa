"""
main_stage2.py — Stage 2: Biom-Conditioned Skeleton Predictor
--------------------------------------------------------------
Loads frozen encoder from stage-1 checkpoint.
Trains decoder to predict future skeleton given history + biom condition.

Run:
    python main_stage2.py --config config_stage2.yaml
"""

import argparse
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

from dataloader_stage2 import build_stage2_dataloader, COND_NAMES, N_COND
from models.model_stage2 import BiomConditionedModel


# ──────────────────────────────────────────────────────────────
# Loss
# pos loss on joint positions (dims 4:67), rot loss on rotations (dims 67:193)
# main MSE on full 263-dim
# ──────────────────────────────────────────────────────────────
def compute_loss(pred, target):
    """
    pred   : (B, F, 263)
    target : (B, F, 263)
    """
    mse = F.mse_loss(pred, target)
    mae = F.l1_loss( pred, target)

    # auxiliary: joint position loss (dims 4:67)
    pos_loss = F.mse_loss(pred[..., 4:67], target[..., 4:67])

    # auxiliary: joint rotation loss (dims 67:193)
    rot_loss = F.mse_loss(pred[..., 67:193], target[..., 67:193])

    loss = mse + 0.5 * mae + 0.3 * pos_loss + 0.2 * rot_loss

    return {
        "loss"    : loss,
        "mse"     : mse,
        "mae"     : mae,
        "pos_loss": pos_loss,
        "rot_loss": rot_loss,
    }


# ──────────────────────────────────────────────────────────────
# LR schedule
# ──────────────────────────────────────────────────────────────
def get_cosine_schedule(optimizer, warmup_steps, total_steps, min_lr=1e-6):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr + 0.5 * (1 - min_lr) * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ──────────────────────────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────────────────────────
def save_checkpoint(model, optimizer, scheduler, epoch, loss, path):
    torch.save({
        "epoch"    : epoch,
        "model"    : model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "loss"     : loss,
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
# Train / Val
# ──────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, device, epoch):
    model.train()
    totals    = {"loss": 0, "mse": 0, "mae": 0, "pos_loss": 0, "rot_loss": 0}
    n_batches = len(loader)

    for i, batch in enumerate(loader):
        history = batch["history_motion"].to(device)   # (B, H, 263)
        cond    = batch["biom_cond"].to(device)         # (B, C)
        target  = batch["future_motion"].to(device)     # (B, F, 263)

        pred = model(history, cond)                     # (B, F, 263)
        out  = compute_loss(pred, target)

        optimizer.zero_grad()
        out["loss"].backward()
        nn.utils.clip_grad_norm_(model.trainable_params(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        for k in totals:
            totals[k] += out[k].item()

        global_step = epoch * n_batches + i
        if i % 50 == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"  epoch {epoch:3d}  step {i:5d}/{n_batches}  "
                  f"loss={out['loss'].item():.4f}  "
                  f"pos={out['pos_loss'].item():.4f}  "
                  f"rot={out['rot_loss'].item():.4f}  "
                  f"lr={lr:.2e}")
            wandb.log({
                "train/loss"    : out["loss"].item(),
                "train/mse"     : out["mse"].item(),
                "train/mae"     : out["mae"].item(),
                "train/pos_loss": out["pos_loss"].item(),
                "train/rot_loss": out["rot_loss"].item(),
                "train/lr"      : lr,
            }, step=global_step)

    avg = {k: v / n_batches for k, v in totals.items()}
    wandb.log({f"train/epoch_{k}": v for k, v in avg.items()})
    return avg["loss"]


@torch.no_grad()
def validate(model, loader, device, epoch):
    model.eval()
    totals = {"loss": 0, "mse": 0, "mae": 0, "pos_loss": 0, "rot_loss": 0}

    for batch in loader:
        history = batch["history_motion"].to(device)
        cond    = batch["biom_cond"].to(device)
        target  = batch["future_motion"].to(device)
        pred    = model(history, cond)
        out     = compute_loss(pred, target)
        for k in totals:
            totals[k] += out[k].item()

    n   = len(loader)
    avg = {k: v / n for k, v in totals.items()}
    print(f"  [val] epoch {epoch}  "
          f"loss={avg['loss']:.4f}  "
          f"pos={avg['pos_loss']:.4f}  "
          f"rot={avg['rot_loss']:.4f}")
    wandb.log({f"val/{k}": v for k, v in avg.items()})
    return avg["loss"]


# ──────────────────────────────────────────────────────────────
# Config helper
# ──────────────────────────────────────────────────────────────
def flat_config(cfg, prefix=""):
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flat_config(v, key))
        else:
            out[key] = v
    return out


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config_stage2.yaml")
    return p.parse_args()


def main():
    args = get_args()
    cfg  = yaml.safe_load(open(args.config))

    d_cfg = cfg["data"]
    m_cfg = cfg["model"]
    t_cfg = cfg["train"]
    l_cfg = cfg["log"]

    random.seed(t_cfg["seed"])
    np.random.seed(t_cfg["seed"])
    torch.manual_seed(t_cfg["seed"])

    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"device : {device}")

    out_dir = Path(l_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if l_cfg.get("wandb_offline"):
        os.environ["WANDB_MODE"] = "offline"
    wandb.init(
        project = l_cfg["wandb_project"],
        name    = l_cfg.get("wandb_run"),
        config  = flat_config(cfg),
        dir     = str(out_dir),
    )

    # data
    train_loader = build_stage2_dataloader(
        data_root      = d_cfg["data_root"],
        biom_root      = d_cfg["biom_root"],
        split          = "train",
        history_frames = d_cfg["history_frames"],
        future_frames  = d_cfg["future_frames"],
        stride         = d_cfg["stride"],
        batch_size     = t_cfg["batch_size"],
        num_workers    = d_cfg["num_workers"],
    )
    val_loader = build_stage2_dataloader(
        data_root      = d_cfg["data_root"],
        biom_root      = d_cfg["biom_root"],
        split          = "val",
        history_frames = d_cfg["history_frames"],
        future_frames  = d_cfg["future_frames"],
        stride         = d_cfg["future_frames"],
        batch_size     = t_cfg["batch_size"],
        num_workers    = d_cfg["num_workers"],
    )

    # model
    encoder_cfg = {
        "input_dim" : 263,
        "patch_size": m_cfg["patch_size"],
        "d_model"   : m_cfg["d_model"],
        "nhead"     : m_cfg["nhead"],
        "num_layers": m_cfg["enc_layers"],
    }
    model = BiomConditionedModel(
        encoder_cfg = encoder_cfg,
        n_future    = d_cfg["future_frames"],
        n_cond      = N_COND,
        pred_dim    = m_cfg["pred_dim"],
        pred_nhead  = m_cfg["pred_nhead"],
        pred_layers = m_cfg["pred_layers"],
    ).to(device)

    model.load_encoder(l_cfg["stage1_ckpt"], device=device)

    n_train = sum(p.numel() for p in model.trainable_params())
    print(f"trainable params : {n_train/1e6:.1f}M  (encoder frozen)")
    wandb.summary["trainable_params_M"] = round(n_train / 1e6, 1)
    wandb.summary["cond_features"]      = COND_NAMES

    optimizer = torch.optim.AdamW(
        model.trainable_params(),
        lr           = t_cfg["lr"],
        weight_decay = t_cfg["weight_decay"],
        betas        = (0.9, 0.95),
    )
    total_steps  = t_cfg["epochs"] * len(train_loader)
    warmup_steps = t_cfg["warmup_epochs"] * len(train_loader)
    scheduler    = get_cosine_schedule(optimizer, warmup_steps, total_steps)

    start_epoch = 0
    best_val    = float("inf")
    if l_cfg.get("resume"):
        start_epoch, _ = load_checkpoint(
            model, optimizer, scheduler, l_cfg["resume"], device
        )
        start_epoch += 1

    print(f"\nstage 2 training for {t_cfg['epochs']} epochs")
    print(f"  condition : {COND_NAMES}")
    print(f"  history   : {d_cfg['history_frames']} frames")
    print(f"  future    : {d_cfg['future_frames']} frames  (skeleton 263-dim)\n")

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
                    out_dir / "best_stage2.pt"
                )
                artifact = wandb.Artifact("biom-skeleton-predictor", type="model")
                artifact.add_file(str(out_dir / "best_stage2.pt"))
                wandb.log_artifact(artifact)

        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, train_loss,
                out_dir / f"stage2_epoch_{epoch:03d}.pt"
            )

    wandb.summary["best_val_loss"] = best_val
    wandb.finish()
    print(f"\ndone.  best val loss = {best_val:.4f}")


if __name__ == "__main__":
    main()