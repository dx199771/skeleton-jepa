"""
linear_probe_sjepa_pure.py — Standard 300-epoch Linear Probe for S-JEPA
------------------------------------------------------------------------
Follows the exact protocol from the S-JEPA paper (Section 4.3):
  - Encoder weights FROZEN (never updated)
  - Single Linear(Ce, 60) head trained from scratch
  - SGD + momentum=0.9
  - lr=0.1, cosine decay to 0
  - 300 epochs, batch_size=256
  - Evaluate on NTU60 XSub (60 classes)

Also compares against random encoder (same architecture, no pretraining).

Run:
    python linear_probe_sjepa_pure.py \
        --config config_ntu_sjepa_pure.yaml \
        --ckpt runs_ntu/sjepa_pure/best_sjepa_pure.pt
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from dataloader_ntu import build_ntu_dataloader
from main_ntu_sjepa import SJEPA, SJEPAEncoder

NUM_CLASSES = 60


# ──────────────────────────────────────────────────────────────
# Feature extraction (target encoder, no grad)
# ──────────────────────────────────────────────────────────────
@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    feats, labels = [], []
    for batch in loader:
        motion = batch["motion"].to(device)
        feat   = model.get_features(motion).cpu()   # (B, Ce)
        feats.append(feat)
        labels.extend(batch["label"].tolist())
    return torch.cat(feats).numpy(), np.array(labels)


# ──────────────────────────────────────────────────────────────
# Standard linear probe
# ──────────────────────────────────────────────────────────────
def run_linear_probe(model, train_loader, val_loader, device,
                     Ce, epochs=300, lr=0.1, label="model"):
    """
    Frozen encoder + single Linear head.
    SGD + momentum=0.9 + cosine decay.
    Exactly matches S-JEPA paper Section 4.3.
    """
    # ── freeze encoder completely ─────────────────────────────
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # ── linear head (only trainable part) ─────────────────────
    head      = nn.Linear(Ce, NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(
        head.parameters(), lr=lr, momentum=0.9, weight_decay=0.0
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0.0
    )

    best_acc = 0.0
    history  = []

    print(f"\n[{label}]")
    print(f"  encoder : FROZEN")
    print(f"  head    : Linear({Ce}, {NUM_CLASSES})")
    print(f"  optim   : SGD lr={lr} momentum=0.9 cosine→0")
    print(f"  epochs  : {epochs}  batch=256")
    print(f"  {'ep':>4}  {'train_acc':>9}  {'val_acc':>7}  {'lr':>8}")

    for epoch in range(epochs):
        # ── train head ────────────────────────────────────────
        head.train()
        correct = total = 0

        for batch in train_loader:
            motion = batch["motion"].to(device)
            labels = batch["label"].to(device)

            with torch.no_grad():
                feat = model.get_features(motion)   # (B, Ce)  no grad

            logits = head(feat)
            loss   = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            correct += (logits.argmax(-1) == labels).sum().item()
            total   += labels.size(0)

        scheduler.step()
        train_acc = 100.0 * correct / total

        # ── eval on val ───────────────────────────────────────
        if epoch % 10 == 0 or epoch == epochs - 1:
            head.eval()
            correct = total = 0
            with torch.no_grad():
                for batch in val_loader:
                    motion = batch["motion"].to(device)
                    labels = batch["label"].to(device)
                    feat   = model.get_features(motion)
                    correct += (head(feat).argmax(-1) == labels).sum().item()
                    total   += labels.size(0)

            val_acc  = 100.0 * correct / total
            best_acc = max(best_acc, val_acc)
            lr_now   = optimizer.param_groups[0]["lr"]
            history.append((epoch, train_acc, val_acc))
            print(f"  {epoch:>4}  {train_acc:>8.1f}%  {val_acc:>6.1f}%  {lr_now:>8.2e}")

    return best_acc, history


# ──────────────────────────────────────────────────────────────
# Random encoder wrapper
# ──────────────────────────────────────────────────────────────
class RandomModel(nn.Module):
    """Same architecture as SJEPA but random weights, no pretraining."""

    def __init__(self, cfg):
        super().__init__()
        self.T   = cfg["target_T"]
        self.V   = cfg.get("n_joints", 25)
        self.l   = cfg["segment_len"]
        self.Te  = self.T // self.l
        self.encoder = SJEPAEncoder(
            T=self.T, V=self.V, l=self.l,
            Ce=cfg["Ce"], nhead=cfg["nhead_enc"],
            Le=cfg["Le"], ffn_dim=cfg["ffn_enc"],
            dropout=cfg.get("dropout", 0.0),
        )

    @torch.no_grad()
    def get_features(self, motion_norm):
        B, T_in, _ = motion_norm.shape
        # center crop to target_T
        resized = []
        for b in range(B):
            T   = motion_norm[b].shape[0]
            n   = max(2, int(T * 0.9))
            s   = (T - n) // 2
            clip = motion_norm[b, s:s+n]
            clip_t = clip.T.unsqueeze(0)
            r = torch.nn.functional.interpolate(
                clip_t, size=self.T, mode="linear", align_corners=False
            ).squeeze(0).T
            resized.append(r)
        motion = torch.stack(resized).reshape(B, self.T, self.V, 3)
        feat   = self.encoder(motion)       # (B, N, Ce)
        return feat.mean(dim=1)             # (B, Ce)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",    type=str, required=True)
    p.add_argument("--ckpt",      type=str, default=None)
    p.add_argument("--epochs",    type=int, default=300)
    p.add_argument("--lr",        type=float, default=0.1)
    p.add_argument("--no_random", action="store_true",
                   help="skip random encoder comparison")
    return p.parse_args()


def main():
    args  = get_args()
    cfg   = yaml.safe_load(open(args.config))
    d_cfg = cfg["data"]
    m_cfg = cfg["model"]
    t_cfg = cfg["train"]
    l_cfg = cfg["log"]

    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else "cpu"
    )
    Ce = m_cfg["Ce"]
    print(f"device      : {device}")
    print(f"Ce          : {Ce}")
    print(f"num_classes : {NUM_CLASSES}  (random chance = {100/NUM_CLASSES:.1f}%)")
    print(f"protocol    : SGD lr={args.lr} cosine  epochs={args.epochs}  batch=256")

    # ── dataloaders (batch=256 per paper) ─────────────────────
    train_loader, _, _, _ = build_ntu_dataloader(
        npz_path    = d_cfg["npz_path"],
        split       = "train",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],   # no overlap
        batch_size  = 256,
        num_workers = d_cfg["num_workers"],
    )
    val_loader, _, _, _ = build_ntu_dataloader(
        npz_path    = d_cfg["npz_path"],
        split       = "test",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],
        batch_size  = 256,
        num_workers = d_cfg["num_workers"],
    )

    # ── pretrained model ──────────────────────────────────────
    ckpt_path = args.ckpt or str(
        Path(l_cfg["output_dir"]) / "best_sjepa_pure.pt"
    )
    m_cfg["window_size"] = d_cfg["window_size"]

    pretrained = SJEPA(m_cfg).to(device)
    ckpt       = torch.load(ckpt_path, map_location=device)
    pretrained.load_state_dict(ckpt["model"])
    print(f"\npretrained  : {ckpt_path}  (epoch {ckpt['epoch']}  loss={ckpt['loss']:.4f})")

    # ── random model ──────────────────────────────────────────
    if not args.no_random:
        random_model = RandomModel(m_cfg).to(device)
        print(f"random      : same architecture, random weights")

    # ── run probes ────────────────────────────────────────────
    print("\n" + "═"*60)
    best_pre, hist_pre = run_linear_probe(
        pretrained, train_loader, val_loader, device,
        Ce=Ce, epochs=args.epochs, lr=args.lr, label="PRETRAINED",
    )

    if not args.no_random:
        print("\n" + "═"*60)
        best_rnd, hist_rnd = run_linear_probe(
            random_model, train_loader, val_loader, device,
            Ce=Ce, epochs=args.epochs, lr=args.lr, label="RANDOM",
        )

    # ── summary ───────────────────────────────────────────────
    print("\n" + "═"*60)
    print("SUMMARY — Linear Probe (frozen encoder)")
    print("═"*60)
    print(f"  random chance              : {100/NUM_CLASSES:.1f}%")
    if not args.no_random:
        print(f"  random encoder  best acc   : {best_rnd:.1f}%")
    print(f"  pretrained      best acc   : {best_pre:.1f}%")
    if not args.no_random:
        print(f"  gain                       : {best_pre - best_rnd:+.1f}%")
    print()
    print("  Paper reference (NTU60 XSub):")
    print("    SkeletonMAE  : 74.8%")
    print("    MAMP         : 84.9%")
    print("    S-JEPA       : 85.3%")
    print()

    if best_pre >= 80:
        print(f"  ✅ Strong ({best_pre:.1f}%) — on par with SOTA")
    elif best_pre >= 60:
        print(f"  ⚠️  Moderate ({best_pre:.1f}%) — more pretraining epochs needed")
    else:
        print(f"  ❌ Weak ({best_pre:.1f}%) — check pretraining quality")

    # ── epoch curve ───────────────────────────────────────────
    print(f"\n  epoch curve (every 10 epochs):")
    if not args.no_random:
        print(f"  {'ep':>4}  {'pretrained':>11}  {'random':>8}  {'gain':>6}")
        rnd_dict = {ep: va for ep, _, va in hist_rnd}
        for ep, ta, va in hist_pre:
            rnd_va = rnd_dict.get(ep, 0.0)
            print(f"  {ep:>4}  {va:>10.1f}%  {rnd_va:>7.1f}%  {va-rnd_va:>+5.1f}%")
    else:
        print(f"  {'ep':>4}  {'pretrained':>11}")
        for ep, ta, va in hist_pre:
            print(f"  {ep:>4}  {va:>10.1f}%")


if __name__ == "__main__":
    main()