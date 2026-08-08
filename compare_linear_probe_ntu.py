"""
compare_linear_probe_ntu.py — Linear probe on NTU60 XSub (60-class)
--------------------------------------------------------------------
Compares pretrained JEPA encoder vs random encoder via:
  1. kNN (no training)
  2. Linear probe (frozen encoder + single Linear layer)

Run:
    python compare_linear_probe_ntu.py --config config_ntu.yaml --ckpt runs_ntu/best_ntu.pt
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
from main_ntu_sjepa import SkeletonJEPA
from models.skeleton_vit import SkeletonViT

NUM_CLASSES = 60


# ──────────────────────────────────────────────────────────────
# Feature extraction
# ──────────────────────────────────────────────────────────────
@torch.no_grad()
def extract_features(encoder, loader, device, max_batches=200):
    encoder.eval()
    feats, labels = [], []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        motion = batch["motion"].to(device)
        feat   = encoder(motion).mean(dim=1).cpu()   # (B, d_model)
        feats.append(feat)
        labels.extend(batch["label"].tolist())
    return torch.cat(feats).numpy(), np.array(labels)


# ──────────────────────────────────────────────────────────────
# kNN evaluation
# ──────────────────────────────────────────────────────────────
def knn_eval(encoder, train_loader, val_loader, device, k=5, label="encoder"):
    from sklearn.neighbors import KNeighborsClassifier

    print(f"  [{label}]  extracting features ...")
    train_feats, train_labels = extract_features(encoder, train_loader, device)
    val_feats,   val_labels   = extract_features(encoder, val_loader,   device)

    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(train_feats, train_labels)
    acc = 100.0 * knn.score(val_feats, val_labels)
    print(f"  [{label}]  kNN (k={k}) val acc = {acc:.1f}%")
    return acc


# ──────────────────────────────────────────────────────────────
# Linear probe
# ──────────────────────────────────────────────────────────────
def linear_probe(encoder, train_loader, val_loader, device,
                 d_model, epochs=300, lr=0.1, label="encoder"):
    """
    Standard linear evaluation protocol (S-JEPA / MAMP style):
      - frozen encoder
      - SGD + momentum=0.9
      - lr=0.1 with cosine decay to 0
      - 300 epochs, batch_size=256
    """
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    head      = nn.Linear(d_model, NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(head.parameters(), lr=lr,
                                momentum=0.9, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0.0
    )
    best_acc  = 0.0
    history   = []

    print(f"\n  [{label}]  training linear probe ({epochs} epochs) ...")
    print(f"  {'ep':>4}  {'train_acc':>9}  {'val_acc':>7}")

    for epoch in range(epochs):
        head.train()
        correct = total = 0
        for batch in train_loader:
            motion = batch["motion"].to(device)
            labels = batch["label"].to(device)
            with torch.no_grad():
                feat = encoder(motion).mean(dim=1)   # (B, d_model)
            logits = head(feat)
            loss   = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(-1) == labels).sum().item()
            total   += labels.size(0)
        scheduler.step()
        train_acc = 100.0 * correct / total

        head.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                motion = batch["motion"].to(device)
                labels = batch["label"].to(device)
                feat   = encoder(motion).mean(dim=1)
                correct += (head(feat).argmax(-1) == labels).sum().item()
                total   += labels.size(0)
        val_acc  = 100.0 * correct / total
        best_acc = max(best_acc, val_acc)
        history.append((train_acc, val_acc))
        print(f"  {epoch:>4}  {train_acc:>8.1f}%  {val_acc:>6.1f}%")

    return best_acc, history


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",  type=str, required=True)
    p.add_argument("--ckpt",    type=str, default=None)
    p.add_argument("--epochs",  type=int, default=300)
    p.add_argument("--lr",      type=float, default=0.1)
    p.add_argument("--knn_k",   type=int, default=5)
    p.add_argument("--no_knn",  action="store_true")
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
        "mps"  if torch.backends.mps.is_available() else "cpu"
    )
    print(f"device      : {device}")
    print(f"num_classes : {NUM_CLASSES}  (random baseline = {100/NUM_CLASSES:.1f}%)")

    # standard protocol uses batch_size=256
    probe_batch = 256
    train_loader, _, _, _ = build_ntu_dataloader(
        npz_path    = d_cfg["npz_path"],
        split       = "train",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],   # no overlap for probe
        batch_size  = probe_batch,
        num_workers = d_cfg["num_workers"],
    )
    val_loader, _, _, _ = build_ntu_dataloader(
        npz_path    = d_cfg["npz_path"],
        split       = "test",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],
        batch_size  = probe_batch,
        num_workers = d_cfg["num_workers"],
    )

    d_model = m_cfg["d_model"]

    # pretrained encoder
    ckpt_path = args.ckpt or str(Path(l_cfg["output_dir"]) / "best_ntu.pt")
    jepa      = SkeletonJEPA(m_cfg).to(device)
    ckpt      = torch.load(ckpt_path, map_location=device)
    jepa.load_state_dict(ckpt["model"])
    pretrained_encoder = jepa.encoder
    print(f"pretrained : {ckpt_path}  (epoch {ckpt['epoch']})")

    # random encoder
    random_encoder = SkeletonViT(
        input_dim  = m_cfg["input_dim"],
        patch_size = m_cfg["patch_size"],
        d_model    = d_model,
        nhead      = m_cfg["nhead"],
        num_layers = m_cfg["enc_layers"],
    ).to(device)
    print(f"random     : same architecture, random weights")

    # ── kNN ──────────────────────────────────────────────────
    if not args.no_knn:
        print("\n" + "═"*55)
        print("kNN Evaluation (no training)")
        print("═"*55)
        knn_pre = knn_eval(pretrained_encoder, train_loader, val_loader,
                           device, k=args.knn_k, label="pretrained")
        knn_rnd = knn_eval(random_encoder,     train_loader, val_loader,
                           device, k=args.knn_k, label="random    ")
        print(f"\n  kNN gain : {knn_pre - knn_rnd:+.1f}%")

    # ── Linear Probe ─────────────────────────────────────────
    print("\n" + "═"*55)
    print("Linear Probe")
    print("═"*55)

    best_pre, hist_pre = linear_probe(
        pretrained_encoder, train_loader, val_loader, device,
        d_model, epochs=args.epochs, lr=args.lr, label="pretrained",
    )
    best_rnd, hist_rnd = linear_probe(
        random_encoder, train_loader, val_loader, device,
        d_model, epochs=args.epochs, lr=args.lr, label="random    ",
    )

    gain = best_pre - best_rnd
    print("\n" + "═"*55)
    print("SUMMARY")
    print("═"*55)
    print(f"  random baseline (chance) : {100/NUM_CLASSES:.1f}%")
    if not args.no_knn:
        print(f"  random encoder   kNN     : {knn_rnd:.1f}%")
        print(f"  pretrained       kNN     : {knn_pre:.1f}%")
    print(f"  random encoder   linear  : {best_rnd:.1f}%")
    print(f"  pretrained       linear  : {best_pre:.1f}%")
    print(f"  linear probe gain        : {gain:+.1f}%")
    print()
    if gain > 5:
        print("  ✅ JEPA pretraining significantly helps classification")
    elif gain > 1:
        print("  ⚠️  JEPA helps a little")
    else:
        print("  ❌ JEPA did not help  → encoder likely collapsed")

    print(f"\n  {'ep':>4}  {'pretrained':>10}  {'random':>8}  {'gain':>6}")
    for ep, ((_, vp), (_, vr)) in enumerate(zip(hist_pre, hist_rnd)):
        print(f"  {ep:>4}  {vp:>9.1f}%  {vr:>7.1f}%  {vp-vr:>+5.1f}%")


if __name__ == "__main__":
    main()