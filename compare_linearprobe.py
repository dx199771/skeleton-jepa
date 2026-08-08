"""
compare_prediction.py — Pretrained vs Random encoder on skeleton prediction
---------------------------------------------------------------------------
Trains a lightweight decoder on top of frozen encoder to predict future
skeleton frames. Evaluates with MPJPE (mm).

If pretrained << random MPJPE → encoder learned useful temporal structure.
If pretrained ≈  random MPJPE → encoder did not help prediction.

Run:
    python compare_prediction.py --config config.yaml --ckpt runs/best.pt
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from dataloader import build_dataloader
from main import SkeletonJEPA
from models.skeleton_vit import SkeletonViT, TransformerBlock


# ──────────────────────────────────────────────────────────────
# HumanML3D 263-dim layout
# [4:67]  joint_pos: 21 joints x 3 (root-relative)
# ──────────────────────────────────────────────────────────────
def mpjpe(pred, target, mean, std, input_dim=263):
    """
    pred   : (B, F, D) normalised   D=263 or D=66
    target : (B, F, D) normalised

    Returns mean MPJPE in mm over the batch.
    """
    mean_t = torch.from_numpy(mean).to(pred.device)
    std_t  = torch.from_numpy(std ).to(pred.device)

    pred_raw   = pred   * std_t + mean_t
    target_raw = target * std_t + mean_t

    B, F, _ = pred_raw.shape

    if input_dim == 263:
        # joint positions at dims [4:67] = 21 joints x 3
        pred_j   = pred_raw[...,   4:67].reshape(B, F, 21, 3)
        target_j = target_raw[..., 4:67].reshape(B, F, 21, 3)
    else:
        # joints3d: (B, F, 66) = (B, F, 22*3)
        pred_j   = pred_raw.reshape(B, F, 22, 3)
        target_j = target_raw.reshape(B, F, 22, 3)

    mpjpe_m = (pred_j - target_j).norm(dim=-1).mean()
    return mpjpe_m.item() * 1000.0


# ──────────────────────────────────────────────────────────────
# Lightweight decoder: latent → future skeleton
# Same as BaselineDecoder in main_stage2_baseline.py
# ──────────────────────────────────────────────────────────────
class LightDecoder(nn.Module):
    def __init__(self, d_model, n_future, out_dim=263, pred_dim=256, nhead=4, num_layers=4):
        super().__init__()
        self.n_future   = n_future
        self.input_proj = nn.Linear(d_model, pred_dim)
        self.future_pos = nn.Parameter(
            torch.randn(1, n_future, pred_dim) * 0.02
        )
        self.blocks = nn.ModuleList([
            TransformerBlock(pred_dim, nhead, mlp_ratio=2.0)
            for _ in range(num_layers)
        ])
        self.norm     = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, out_dim)

    def forward(self, context):
        B   = context.size(0)
        src = self.input_proj(context)
        last    = src[:, -1:, :].expand(B, self.n_future, -1)
        queries = last + self.future_pos.expand(B, -1, -1)
        x = torch.cat([src, queries], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.out_proj(self.norm(x)[:, -self.n_future:])


def compute_loss(pred, target):
    mse      = F.mse_loss(pred, target)
    mae      = F.l1_loss(pred, target)
    pred_vel = pred[:, 1:] - pred[:, :-1]
    tgt_vel  = target[:, 1:] - target[:, :-1]
    vel_loss = F.mse_loss(pred_vel, tgt_vel)
    D = pred.shape[-1]
    if D == 263:
        # feat263: separate pos/rot velocity losses
        pos_vel = F.mse_loss(pred_vel[..., 4:67],   tgt_vel[..., 4:67])
        rot_vel = F.mse_loss(pred_vel[..., 67:193], tgt_vel[..., 67:193])
        return mse + mae + 2.0 * vel_loss + 4.0 * pos_vel + 2.0 * rot_vel
    else:
        # joints3d (66-dim): only overall vel loss
        return mse + mae + 2.0 * vel_loss


# ──────────────────────────────────────────────────────────────
# Train + evaluate one encoder
# ──────────────────────────────────────────────────────────────
def run_experiment(
    encoder,
    train_loader,
    val_loader,
    device,
    mean, std,
    d_model,
    n_future,
    epochs,
    lr,
    label,
    input_dim = 263,
):
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    decoder = LightDecoder(d_model, n_future, out_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=lr,
                                  weight_decay=1e-4, betas=(0.9, 0.95))
    total_steps  = epochs * len(train_loader)
    warmup_steps = max(1, total_steps // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 1e-6 + 0.5 * (1 - 1e-6) * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_mpjpe = float("inf")
    history    = []

    print(f"\n  [{label}]  training decoder ({epochs} epochs, n_future={n_future}) ...")
    print(f"  {'ep':>3}  {'train_loss':>10}  {'val_mpjpe':>10}  {'pred_std':>8}  {'gt_std':>7}")

    for epoch in range(epochs):
        decoder.train()
        total_loss = 0.0

        for batch in train_loader:
            # split window into history (first half) + future (second half)
            motion = batch["motion"].to(device)      # (B, W, 263)
            W      = motion.shape[1]
            h      = W - n_future
            history_motion = motion[:, :h]
            future_motion  = motion[:, h:h + n_future]

            with torch.no_grad():
                latent = encoder(history_motion)     # (B, h, d_model)

            pred = decoder(latent)                   # (B, n_future, 263)
            loss = compute_loss(pred, future_motion)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # ── val ──────────────────────────────────────────────
        decoder.eval()
        all_mpjpe  = []
        pred_stds  = []
        gt_stds    = []

        with torch.no_grad():
            for batch in val_loader:
                motion = batch["motion"].to(device)
                W      = motion.shape[1]
                h      = W - n_future
                history_motion = motion[:, :h]
                future_motion  = motion[:, h:h + n_future]

                latent = encoder(history_motion)
                pred   = decoder(latent)

                all_mpjpe.append(mpjpe(pred, future_motion, mean, std, input_dim))
                pred_stds.append(pred.std().item())
                gt_stds.append(future_motion.std().item())

        val_mpjpe = np.mean(all_mpjpe)
        pred_std  = np.mean(pred_stds)
        gt_std    = np.mean(gt_stds)
        best_mpjpe = min(best_mpjpe, val_mpjpe)
        history.append(val_mpjpe)

        print(f"  {epoch:>3}  {total_loss/len(train_loader):>10.4f}  "
              f"{val_mpjpe:>9.1f}mm  {pred_std:>8.4f}  {gt_std:>7.4f}")

    return best_mpjpe, history


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",   type=str, required=True)
    p.add_argument("--ckpt",     type=str, default=None)
    p.add_argument("--epochs",   type=int, default=20)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--n_future", type=int, default=20,
                   help="frames to predict (default 20 = 1s @ 20fps)")
    return p.parse_args()


def main():
    args = get_args()
    cfg  = yaml.safe_load(open(args.config))
    d_cfg = cfg["data"]
    m_cfg = cfg["model"]
    t_cfg = cfg["train"]
    l_cfg = cfg["log"]

    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"device   : {device}")
    print(f"n_future : {args.n_future} frames = {args.n_future/20:.1f}s")

    # normalisation stats for MPJPE
    data_root = Path(d_cfg["data_root"])
    
    stats_path = data_root / "joints3d_stats.npz"
    
    stats     = np.load(stats_path)
    mean = stats["mean"].astype(np.float32)   # (66,)
    std  = stats["std"].astype(np.float32)    # (66,)
    
    # mean = np.load(data_root / "Mean.npy").astype(np.float32)
    # std  = np.load(data_root / "Std.npy" ).astype(np.float32)
    
    std  = np.where(std < 1e-6, 1.0, std)

    # window must be larger than n_future
    window_size = d_cfg["window_size"]
    assert window_size > args.n_future, \
        f"window_size ({window_size}) must be > n_future ({args.n_future})"

    train_loader = build_dataloader(
        data_root   = d_cfg["data_root"],
        split       = "train",
        window_size = window_size,
        stride      = d_cfg["stride"],
        batch_size  = t_cfg["batch_size"],
        num_workers = d_cfg["num_workers"],
        input_type  = d_cfg.get("input_type", "feat263"),
    )
    val_loader = build_dataloader(
        data_root   = d_cfg["data_root"],
        split       = "val",
        window_size = window_size,
        stride      = window_size,
        batch_size  = t_cfg["batch_size"],
        num_workers = d_cfg["num_workers"],
        input_type  = d_cfg.get("input_type", "feat263"),
    )

    d_model = m_cfg["d_model"]

    # ── pretrained encoder ────────────────────────────────────
    ckpt_path = args.ckpt or str(Path(l_cfg["output_dir"]) / "best.pt")
    jepa      = SkeletonJEPA(m_cfg).to(device)
    ckpt      = torch.load(ckpt_path, map_location=device)
    jepa.load_state_dict(ckpt["model"])
    pretrained_encoder = jepa.encoder
    print(f"pretrained : {ckpt_path}  (epoch {ckpt['epoch']})")

    # ── random encoder (same arch, untrained) ─────────────────
    random_encoder = SkeletonViT(
        input_dim  = m_cfg["input_dim"],
        patch_size = m_cfg["patch_size"],
        d_model    = d_model,
        nhead      = m_cfg["nhead"],
        num_layers = m_cfg["enc_layers"],
    ).to(device)
    print(f"random     : same architecture, random weights")

    # ── run experiments ───────────────────────────────────────
    print("\n" + "═"*60)
    input_dim = m_cfg["input_dim"]

    mpjpe_pretrained, hist_pretrained = run_experiment(
        encoder      = pretrained_encoder,
        train_loader = train_loader,
        val_loader   = val_loader,
        device       = device,
        mean         = mean, std = std,
        d_model      = d_model,
        n_future     = args.n_future,
        epochs       = args.epochs,
        lr           = args.lr,
        label        = "pretrained",
        input_dim    = input_dim,
    )

    print("\n" + "═"*60)
    mpjpe_random, hist_random = run_experiment(
        encoder      = random_encoder,
        train_loader = train_loader,
        val_loader   = val_loader,
        device       = device,
        mean         = mean, std = std,
        d_model      = d_model,
        n_future     = args.n_future,
        epochs       = args.epochs,
        lr           = args.lr,
        label        = "random    ",
        input_dim    = input_dim,
    )

    # ── summary ───────────────────────────────────────────────
    gain = mpjpe_random - mpjpe_pretrained   # positive = pretrained better
    print("\n" + "═"*60)
    print("SUMMARY")
    print("═"*60)
    print(f"  pretrained encoder  best MPJPE : {mpjpe_pretrained:.1f} mm")
    print(f"  random     encoder  best MPJPE : {mpjpe_random:.1f} mm")
    print(f"  MPJPE improvement              : {gain:+.1f} mm")
    print()

    if gain > 10:
        print("  ✅ pretrained encoder significantly reduces prediction error")
        print("     JEPA learned useful temporal structure")
    elif gain > 3:
        print("  ⚠️  pretrained encoder helps a little")
    else:
        print("  ❌ pretrained encoder did not help prediction")
        print("     → encoder temporal info likely collapsed (check adj_token_sim)")

    # epoch curve
    print(f"\n  {'ep':>3}  {'pretrained':>12}  {'random':>8}  {'gain':>8}")
    for ep, (mp, mr) in enumerate(zip(hist_pretrained, hist_random)):
        print(f"  {ep:>3}  {mp:>10.1f}mm  {mr:>7.1f}mm  {mr-mp:>+7.1f}mm")


if __name__ == "__main__":
    main()