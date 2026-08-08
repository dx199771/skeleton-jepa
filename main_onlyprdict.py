"""
main_stage2_baseline.py — Baseline: history skeleton → future skeleton
-----------------------------------------------------------------------
No biom condition. Verifies decoder can predict future motion
from frozen encoder latent.

Key change from previous version:
  - Grouped weighted loss: joint pos/rot/vel weighted higher than root
  - pos_vel_loss directly targets hand/foot swing detail
  - per-part std logged to wandb for diagnosis

Run:
    python main_stage2_baseline.py --config config_stage2.yaml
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

from dataloader_stage2 import build_stage2_dataloader
from models.skeleton_vit import SkeletonViT, TransformerBlock


# ──────────────────────────────────────────────────────────────
# HumanML3D 263-dim layout (verified)
# [0]       root_ang_vel   1
# [1:3]     root_lin_vel   2
# [3]       root_height    1
# [4:67]    joint_pos     63  = 21 joints x 3
# [67:193]  joint_rot    126  = 21 joints x 6D
# [193:259] joint_vel     66  = 22 joints x 3
# [259:263] foot_contact   4
# ──────────────────────────────────────────────────────────────
DIMS = {
    "root"     : (0,   4),
    "joint_pos": (4,   67),
    "joint_rot": (67,  193),
    "joint_vel": (193, 259),
    "foot"     : (259, 263),
}

# hand/foot joint indices within joint_pos_21 (0-indexed, no pelvis)
# left:  hip0  knee3  ankle6  foot9
# right: hip1  knee4  ankle7  foot10
# wrist: left17 right18  (0-indexed in 21-joint list)
LIMB_JOINTS = [0, 1, 3, 4, 6, 7, 9, 10, 17, 18]   # indices into 21-joint array


# ──────────────────────────────────────────────────────────────
# Baseline Decoder (no condition)
# ──────────────────────────────────────────────────────────────
class BaselineDecoder(nn.Module):
    """
    context : (B, N, d_model)  frozen encoder latent
    returns : (B, F, 263)      predicted future skeleton

    Future query tokens = last context token + learnable per-step
    positional embedding so each future frame differs.
    """
    def __init__(self, d_model, n_future, pred_dim=256, nhead=4, num_layers=4):
        super().__init__()
        self.n_future   = n_future
        self.input_proj = nn.Linear(d_model, pred_dim)
        self.future_query = nn.Parameter(
            torch.randn(1, n_future, pred_dim) * 0.02
        )
        self.blocks = nn.ModuleList([
            TransformerBlock(pred_dim, nhead, mlp_ratio=2.0)
            for _ in range(num_layers)
        ])
        self.norm     = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, 263)

    def forward(self, context):
        B   = context.size(0)
        src = self.input_proj(context)
        last    = src[:, -1:, :].expand(B, self.n_future, -1)
        queries = last + self.future_query.expand(B, -1, -1)
        x = torch.cat([src, queries], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.out_proj(x[:, -self.n_future:])   # (B, F, 263)


# ──────────────────────────────────────────────────────────────
# Full baseline model
# ──────────────────────────────────────────────────────────────
class BaselineModel(nn.Module):
    def __init__(self, encoder_cfg, n_future, pred_dim=256,
                 pred_nhead=4, pred_layers=4):
        super().__init__()
        self.encoder = SkeletonViT(**encoder_cfg)
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        self.decoder = BaselineDecoder(
            d_model    = encoder_cfg["d_model"],
            n_future   = n_future,
            pred_dim   = pred_dim,
            nhead      = pred_nhead,
            num_layers = pred_layers,
        )

    def load_encoder(self, ckpt_path, device="cpu"):
        ckpt  = torch.load(ckpt_path, map_location=device)
        state = ckpt["model"]
        enc_state = {
            k.replace("encoder.", ""): v
            for k, v in state.items()
            if k.startswith("encoder.")
            and not k.startswith("encoder.target")
        }
        missing, unexpected = self.encoder.load_state_dict(enc_state, strict=False)
        print(f"  encoder loaded from {ckpt_path}")
        if missing:    print(f"  missing    : {missing[:3]}")
        if unexpected: print(f"  unexpected : {unexpected[:3]}")

    def forward(self, history_motion):
        with torch.no_grad():
            latent = self.encoder(history_motion)
        return self.decoder(latent)

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]


# ──────────────────────────────────────────────────────────────
# Grouped weighted loss
# ──────────────────────────────────────────────────────────────
def compute_loss(pred, target, weights=None):
    """
    pred   : (B, F, 263)
    target : (B, F, 263)

    Loss groups (tunable via weights dict):
      root     : dims [0:4]    root velocity/height — already learning, down-weight
      pos      : dims [4:67]   joint positions
      rot      : dims [67:193] joint rotations (6D)
      vel      : dims [193:259]joint velocities
      foot     : dims [259:263]foot contact

    Velocity losses (frame-diff):
      pos_vel  : position frame-difference  ← KEY for hand/foot swing
      rot_vel  : rotation frame-difference
    """
    if weights is None:
        weights = {
            "root"    : 0.5,
            "pos"     : 3.0,
            "rot"     : 2.0,
            "vel"     : 1.0,
            "foot"    : 1.0,
            "pos_vel" : 5.0,   # highest — directly targets hand/foot swing
            "rot_vel" : 3.0,
        }

    s, e = DIMS["root"]
    root_loss = F.mse_loss(pred[..., s:e], target[..., s:e])

    s, e = DIMS["joint_pos"]
    pos_loss  = F.mse_loss(pred[..., s:e], target[..., s:e])

    s, e = DIMS["joint_rot"]
    rot_loss  = F.mse_loss(pred[..., s:e], target[..., s:e])

    s, e = DIMS["joint_vel"]
    vel_loss  = F.mse_loss(pred[..., s:e], target[..., s:e])

    s, e = DIMS["foot"]
    foot_loss = F.mse_loss(pred[..., s:e], target[..., s:e])

    # frame-difference (velocity) losses
    pred_diff   = pred[:, 1:]   - pred[:, :-1]    # (B, F-1, 263)
    target_diff = target[:, 1:] - target[:, :-1]

    s, e = DIMS["joint_pos"]
    pos_vel_loss = F.mse_loss(pred_diff[..., s:e], target_diff[..., s:e])

    s, e = DIMS["joint_rot"]
    rot_vel_loss = F.mse_loss(pred_diff[..., s:e], target_diff[..., s:e])

    loss = (
        weights["root"]    * root_loss
      + weights["pos"]     * pos_loss
      + weights["rot"]     * rot_loss
      + weights["vel"]     * vel_loss
      + weights["foot"]    * foot_loss
      + weights["pos_vel"] * pos_vel_loss
      + weights["rot_vel"] * rot_vel_loss
    )

    return {
        "loss"       : loss,
        "root_loss"  : root_loss,
        "pos_loss"   : pos_loss,
        "rot_loss"   : rot_loss,
        "vel_loss"   : vel_loss,
        "foot_loss"  : foot_loss,
        "pos_vel"    : pos_vel_loss,
        "rot_vel"    : rot_vel_loss,
    }


def per_part_std(tensor):
    """Return dict of per-group std for diagnosis logging."""
    out = {}
    for name, (s, e) in DIMS.items():
        out[name] = tensor[..., s:e].std().item()
    return out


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
# Checkpoint
# ──────────────────────────────────────────────────────────────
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
LOSS_KEYS = ["loss","root_loss","pos_loss","rot_loss",
             "vel_loss","foot_loss","pos_vel","rot_vel"]

def train_one_epoch(model, loader, optimizer, scheduler, device, epoch):
    model.train()
    totals    = {k: 0.0 for k in LOSS_KEYS}
    n_batches = len(loader)

    for i, batch in enumerate(loader):
        history = batch["history_motion"].to(device)
        target  = batch["future_motion"].to(device)

        pred = model(history)
        out  = compute_loss(pred, target)

        optimizer.zero_grad()
        out["loss"].backward()
        nn.utils.clip_grad_norm_(model.trainable_params(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        for k in LOSS_KEYS:
            totals[k] += out[k].item()

        global_step = epoch * n_batches + i
        if i % 50 == 0:
            lr = optimizer.param_groups[0]["lr"]

            # per-part std for diagnosing hand/foot detail
            pred_parts = per_part_std(pred)
            gt_parts   = per_part_std(target)

            print(f"  epoch {epoch:3d}  step {i:5d}/{n_batches}  "
                  f"loss={out['loss'].item():.4f}  "
                  f"pos_vel={out['pos_vel'].item():.4f}  "
                  f"pos_ratio={pred_parts['joint_pos']/(gt_parts['joint_pos']+1e-6):.3f}  "
                  f"rot_ratio={pred_parts['joint_rot']/(gt_parts['joint_rot']+1e-6):.3f}  "
                  f"lr={lr:.2e}")

            log_dict = {f"train/{k}": out[k].item() for k in LOSS_KEYS}
            log_dict["train/lr"] = lr
            # per-part std ratios
            for part in DIMS:
                log_dict[f"train/ratio_{part}"] = (
                    pred_parts[part] / (gt_parts[part] + 1e-6)
                )
            wandb.log(log_dict, step=global_step)

    avg = {k: v / n_batches for k, v in totals.items()}
    wandb.log({f"train/epoch_{k}": v for k, v in avg.items()})
    return avg["loss"]


@torch.no_grad()
def validate(model, loader, device, epoch):
    model.eval()
    totals = {k: 0.0 for k in LOSS_KEYS}

    all_pred_parts = {k: [] for k in DIMS}
    all_gt_parts   = {k: [] for k in DIMS}

    for batch in loader:
        history = batch["history_motion"].to(device)
        target  = batch["future_motion"].to(device)
        pred    = model(history)
        out     = compute_loss(pred, target)
        for k in LOSS_KEYS:
            totals[k] += out[k].item()
        for part in DIMS:
            all_pred_parts[part].append(pred[..., DIMS[part][0]:DIMS[part][1]].std().item())
            all_gt_parts[part].append(target[..., DIMS[part][0]:DIMS[part][1]].std().item())

    n   = len(loader)
    avg = {k: v / n for k, v in totals.items()}

    print(f"\n  [val] epoch {epoch}  loss={avg['loss']:.4f}  "
          f"pos_vel={avg['pos_vel']:.4f}")
    print(f"  {'part':12s}  {'GT std':>8}  {'pred std':>8}  {'ratio':>6}  status")
    all_ok = True
    for part in DIMS:
        gt_s   = np.mean(all_gt_parts[part])
        pred_s = np.mean(all_pred_parts[part])
        ratio  = pred_s / (gt_s + 1e-6)
        status = "✅" if ratio > 0.5 else ("⚠️ " if ratio > 0.2 else "❌")
        if ratio < 0.5: all_ok = False
        print(f"  {part:12s}  {gt_s:>8.4f}  {pred_s:>8.4f}  {ratio:>6.3f}  {status}")
    print(f"  {'all parts ok' if all_ok else 'some parts need attention'}")

    log_dict = {f"val/{k}": v for k, v in avg.items()}
    for part in DIMS:
        log_dict[f"val/ratio_{part}"] = (
            np.mean(all_pred_parts[part]) /
            (np.mean(all_gt_parts[part]) + 1e-6)
        )
    log_dict["epoch"] = epoch
    wandb.log(log_dict)
    return avg["loss"]


# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────
def flat_config(cfg, prefix=""):
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict): out.update(flat_config(v, key))
        else: out[key] = v
    return out


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config_stage2.yaml")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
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

    out_dir = Path(l_cfg["output_dir"]) / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    if l_cfg.get("wandb_offline"):
        os.environ["WANDB_MODE"] = "offline"
    wandb.init(
        project = l_cfg["wandb_project"],
        name    = (l_cfg.get("wandb_run") or "baseline") + "_grouped_loss",
        config  = flat_config(cfg),
        dir     = str(out_dir),
    )

    train_loader = build_stage2_dataloader(
        data_root=d_cfg["data_root"], biom_root=d_cfg["biom_root"],
        split="train",
        history_frames=d_cfg["history_frames"], future_frames=d_cfg["future_frames"],
        stride=d_cfg["stride"], batch_size=t_cfg["batch_size"],
        num_workers=d_cfg["num_workers"],
    )
    val_loader = build_stage2_dataloader(
        data_root=d_cfg["data_root"], biom_root=d_cfg["biom_root"],
        split="val",
        history_frames=d_cfg["history_frames"], future_frames=d_cfg["future_frames"],
        stride=d_cfg["future_frames"], batch_size=t_cfg["batch_size"],
        num_workers=d_cfg["num_workers"],
    )

    encoder_cfg = {
        "input_dim" : 263,
        "patch_size": m_cfg["patch_size"],
        "d_model"   : m_cfg["d_model"],
        "nhead"     : m_cfg["nhead"],
        "num_layers": m_cfg["enc_layers"],
    }
    model = BaselineModel(
        encoder_cfg = encoder_cfg,
        n_future    = d_cfg["future_frames"],
        pred_dim    = m_cfg["pred_dim"],
        pred_nhead  = m_cfg["pred_nhead"],
        pred_layers = m_cfg["pred_layers"],
    ).to(device)

    model.load_encoder(l_cfg["stage1_ckpt"], device=device)

    n_train = sum(p.numel() for p in model.trainable_params())
    print(f"trainable params : {n_train/1e6:.1f}M  (encoder frozen)")
    print(f"history : {d_cfg['history_frames']} frames")
    print(f"future  : {d_cfg['future_frames']} frames")
    print(f"\nloss weights:")
    print(f"  root=0.5  pos=3.0  rot=2.0  vel=1.0  foot=1.0")
    print(f"  pos_vel=5.0  rot_vel=3.0  ← key for hand/foot detail\n")
    wandb.summary["trainable_params_M"] = round(n_train / 1e6, 1)

    optimizer = torch.optim.AdamW(
        model.trainable_params(),
        lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"], betas=(0.9, 0.95),
    )
    total_steps  = t_cfg["epochs"] * len(train_loader)
    warmup_steps = t_cfg["warmup_epochs"] * len(train_loader)
    scheduler    = get_cosine_schedule(optimizer, warmup_steps, total_steps)

    start_epoch = 0
    best_val    = float("inf")
    resume_path = l_cfg.get("resume")
    if resume_path and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_val    = ckpt["loss"]
        print(f"  resumed from {resume_path}  (epoch {ckpt['epoch']})")

    print("training ...\n")
    print("watch in wandb:")
    print("  val/ratio_joint_pos  should be > 0.5")
    print("  val/ratio_joint_rot  should be > 0.5")
    print("  val/pos_vel          should keep decreasing\n")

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
                    out_dir / "best_baseline.pt"
                )

        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, train_loss,
                out_dir / f"baseline_epoch_{epoch:03d}.pt"
            )

    wandb.summary["best_val_loss"] = best_val
    wandb.finish()
    print(f"\ndone.  best val loss = {best_val:.4f}")


if __name__ == "__main__":
    main()