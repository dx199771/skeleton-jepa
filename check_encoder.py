"""
check_encoder.py — Quick Stage 1 encoder quality check
-------------------------------------------------------
Three tests without training anything extra:

1. Latent diversity
   Are different motion clips mapped to different latents?
   → compute pairwise cosine similarity across clips

2. Token temporal diversity
   Are different time-step tokens actually different?
   → if all tokens are nearly identical, encoder lost temporal info

3. Motion sensitivity
   Does the latent change when the motion changes?
   → compare latent of walking vs jumping clips

4. Quick masked reconstruction (trains a tiny linear decoder in 1 min)
   → visualise reconstructed skeleton vs GT

Run:
    python check_encoder.py --data_root /path/to/HumanML3D \
                            --ckpt runs/best.pt \
                            --config config.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from dataloader import build_dataloader          # stage1 dataloader
from main import SkeletonJEPA, text_to_action_id, ACTION_KEYWORDS


# ──────────────────────────────────────────────────────────────
# SMPL bones for visualisation
# ──────────────────────────────────────────────────────────────
SMPL_BONES = [
    (0,1),(1,4),(4,7),(7,10),
    (0,2),(2,5),(5,8),(8,11),
    (0,3),(3,6),(6,9),
    (9,12),(12,15),
    (9,13),(13,16),(16,18),(18,20),
    (9,14),(14,17),(17,19),(19,21),
]
LEFT_JOINTS  = {1,4,7,10,13,16,18,20}
RIGHT_JOINTS = {2,5,8,11,14,17,19,21}

def jcol(j):
    if j in LEFT_JOINTS:  return "#4C9BE8"
    if j in RIGHT_JOINTS: return "#E8654C"
    return "#888888"

def draw_skel(ax, joints, bone_col="#555555", alpha=1.0):
    for p,c in SMPL_BONES:
        ax.plot([joints[p,0],joints[c,0]],
                [joints[p,2],joints[c,2]],
                [joints[p,1],joints[c,1]],
                color=bone_col, lw=1.5, alpha=alpha)
    for j in range(22):
        ax.scatter(joints[j,0],joints[j,2],joints[j,1],
                   c=jcol(j),s=18,zorder=5,depthshade=False,alpha=alpha)

def set_ax(ax, joints):
    cx,cy,cz = joints[0,0],joints[0,2],joints[0,1]
    r = 1.0
    ax.set_xlim(cx-r,cx+r); ax.set_ylim(cy-r,cy+r); ax.set_zlim(cz-r,cz+r)
    ax.set_xlabel("X",fontsize=5); ax.set_ylabel("Z",fontsize=5)
    ax.set_zlabel("Y",fontsize=5); ax.tick_params(labelsize=5)


# ──────────────────────────────────────────────────────────────
# 263-dim → joints (root-relative, no heading reconstruction)
# For encoder check, relative positions are fine
# ──────────────────────────────────────────────────────────────
def motion_to_joints_local(motion_norm, mean, std):
    """Returns (T, 22, 3) in root-relative local frame."""
    motion = motion_norm * std + mean
    T = motion.shape[0]
    root_h   = motion[:, 3]
    pos21    = motion[:, 4:67].reshape(T, 21, 3)
    root_xyz = np.zeros((T, 3), dtype=np.float32)
    root_xyz[:, 1] = root_h
    joints = np.concatenate([root_xyz[:,None,:], pos21], axis=1)
    return joints.astype(np.float32)


# ──────────────────────────────────────────────────────────────
# Test 1: Latent diversity across clips
# ──────────────────────────────────────────────────────────────
@torch.no_grad()
def test_latent_diversity(encoder, loader, device, n_batches=20):
    print("\n── Test 1: Latent Diversity ──────────────────────")
    encoder.eval()
    all_latents = []
    all_labels  = []

    for i, batch in enumerate(loader):
        if i >= n_batches: break
        motion = batch["motion"].to(device)
        latent = encoder(motion).mean(dim=1)          # (B, d_model)
        all_latents.append(latent.cpu())
        all_labels.extend([text_to_action_id(t) for t in batch["texts"]])

    feats  = torch.cat(all_latents, dim=0)            # (N, d_model)
    labels = torch.tensor(all_labels)

    # pairwise cosine similarity (sample 200)
    idx   = torch.randperm(len(feats))[:200]
    f     = F.normalize(feats[idx], dim=-1)
    sim   = (f @ f.T)
    # exclude diagonal
    mask  = ~torch.eye(len(f), dtype=torch.bool)
    sim_off = sim[mask]

    print(f"  clips sampled : {len(feats)}")
    print(f"  pairwise cosine sim (off-diag):")
    print(f"    mean = {sim_off.mean():.4f}  (< 0.5 is good)")
    print(f"    std  = {sim_off.std():.4f}")
    print(f"    max  = {sim_off.max():.4f}")

    # same-class vs different-class similarity
    same_sims, diff_sims = [], []
    lbl = labels[idx]
    for ii in range(len(f)):
        for jj in range(ii+1, len(f)):
            v = sim[ii,jj].item()
            if lbl[ii] == lbl[jj]: same_sims.append(v)
            else: diff_sims.append(v)

    if same_sims and diff_sims:
        print(f"  same-class sim  : {np.mean(same_sims):.4f}")
        print(f"  diff-class sim  : {np.mean(diff_sims):.4f}")
        delta = np.mean(same_sims) - np.mean(diff_sims)
        print(f"  delta           : {delta:.4f}  (> 0.05 means encoder separates classes)")
        if delta > 0.05:
            print("  ✅ encoder is separating different motion types")
        else:
            print("  ⚠️  encoder may not distinguish motion types well")

    return feats, labels


# ──────────────────────────────────────────────────────────────
# Test 2: Token temporal diversity
# ──────────────────────────────────────────────────────────────
@torch.no_grad()
def test_token_diversity(encoder, loader, device, n_batches=5):
    print("\n── Test 2: Token Temporal Diversity ─────────────")
    encoder.eval()

    for i, batch in enumerate(loader):
        if i >= n_batches: break
        motion = batch["motion"].to(device)            # (B, T, 263)
        latent = encoder(motion)                       # (B, N, d_model)

        B, N, D = latent.shape
        # cosine similarity between adjacent tokens
        lat_norm = F.normalize(latent, dim=-1)
        adj_sim  = (lat_norm[:, :-1] * lat_norm[:, 1:]).sum(-1)  # (B, N-1)

        # std across tokens (how different are they?)
        tok_std  = latent.std(dim=1).mean().item()    # mean std across feat dim

        print(f"  batch {i}  N_tokens={N}  "
              f"adj_token_sim={adj_sim.mean().item():.4f}  "
              f"token_std={tok_std:.4f}")

    print(f"\n  adj_token_sim interpretation:")
    print(f"    > 0.99  → tokens nearly identical, temporal info lost ❌")
    print(f"    0.8~0.99 → some temporal variation ⚠️")
    print(f"    < 0.8   → good temporal diversity ✅")


# ──────────────────────────────────────────────────────────────
# Test 3: Quick linear reconstruction + visualise
# Trains a tiny Linear(d_model → 263) on 3 epochs, then visualises
# ──────────────────────────────────────────────────────────────
def test_reconstruction(encoder, loader, val_loader, device, mean, std,
                        out_dir, epochs=5):
    print("\n── Test 3: Linear Reconstruction ────────────────")
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    d_model = next(encoder.parameters()).shape[-1] if False else None
    # infer d_model from one batch
    with torch.no_grad():
        batch  = next(iter(loader))
        latent = encoder(batch["motion"].to(device))
        d_model = latent.shape[-1]
        N       = latent.shape[1]

    print(f"  d_model={d_model}  N_tokens={N}")
    print(f"  training linear decoder for {epochs} epochs ...")

    # linear decoder: pool tokens → reconstruct T frames
    # simple: mean pool latent → predict mean of future frames
    # Then per-token → per-frame via Linear
    decoder = nn.Linear(d_model, 263).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)

    for epoch in range(epochs):
        decoder.train()
        total = 0.0
        for batch in loader:
            motion = batch["motion"].to(device)        # (B, T, 263)
            with torch.no_grad():
                latent = encoder(motion)               # (B, N, d_model)

            # mean pool → reconstruct mean motion
            feat  = latent.mean(dim=1)                 # (B, d_model)
            pred  = decoder(feat)                      # (B, 263)
            # target: mean frame of the clip
            tgt   = motion.mean(dim=1)                 # (B, 263)
            loss  = F.mse_loss(pred, tgt)

            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item()

        print(f"    epoch {epoch}  loss={total/len(loader):.4f}")

    # ── visualise reconstruction on val set ───────────────────
    decoder.eval()
    batch  = next(iter(val_loader))
    motion = batch["motion"].to(device)
    texts  = batch["texts"]

    with torch.no_grad():
        latent = encoder(motion)
        feat   = latent.mean(dim=1)
        pred   = decoder(feat)                         # (B, 263) — mean frame

    motion_np = motion.cpu().numpy()                   # (B, T, 263)
    pred_np   = pred.cpu().numpy()                     # (B, 263)

    # pick 4 samples
    n = min(4, motion_np.shape[0])
    fig, axes = plt.subplots(n, 2, figsize=(8, 4*n),
                             subplot_kw={"projection":"3d"})
    if n == 1: axes = axes[np.newaxis]

    for row in range(n):
        # GT: mean frame of the clip
        gt_mean   = motion_np[row].mean(axis=0)        # (263,)
        gt_joints = motion_to_joints_local(
            gt_mean[None], mean, std)[0]               # (22, 3)

        # pred: reconstructed mean frame
        pred_joints = motion_to_joints_local(
            pred_np[row][None], mean, std)[0]

        ax_gt = axes[row, 0]
        ax_gt.cla()
        ax_gt.set_title(f"GT mean frame\n{texts[row][:30]}", fontsize=7)
        draw_skel(ax_gt, gt_joints, "#2EA043")
        set_ax(ax_gt, gt_joints)

        ax_pr = axes[row, 1]
        ax_pr.cla()
        ax_pr.set_title("Reconstructed (linear decoder)", fontsize=7)
        draw_skel(ax_pr, pred_joints, "#E8654C")
        set_ax(ax_pr, pred_joints)

    fig.suptitle("Stage 1 Encoder: Linear Reconstruction\n"
                 "left=GT mean frame  right=reconstructed\n"
                 "Similar posture = encoder captures motion shape", fontsize=9)
    plt.tight_layout()
    out_path = out_dir / "encoder_reconstruction.png"
    fig.savefig(str(out_path), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {out_path}")

    # score: how similar are GT and pred postures?
    gt_all   = torch.from_numpy(np.stack(
        [motion_to_joints_local(motion_np[i].mean(0,keepdims=True), mean, std)[0]
         for i in range(n)])).reshape(n, -1)
    pred_all = torch.from_numpy(np.stack(
        [motion_to_joints_local(pred_np[i:i+1], mean, std)[0]
         for i in range(n)])).reshape(n, -1)
    cos = F.cosine_similarity(gt_all, pred_all).mean().item()
    print(f"  GT vs Pred cosine similarity: {cos:.4f}")
    print(f"    > 0.95 ✅  0.8~0.95 ⚠️  < 0.8 ❌")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",   type=str, required=True)
    p.add_argument("--ckpt",     type=str, default=None)
    p.add_argument("--out_dir",  type=str, default="./encoder_check")
    p.add_argument("--n_batches",type=int, default=20)
    return p.parse_args()


def main():
    args = get_args()
    cfg  = yaml.safe_load(open(args.config))
    d_cfg = cfg["data"]
    l_cfg = cfg["log"]

    device = ("cuda" if torch.cuda.is_available() else
               "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # normalisation stats
    data_root = Path(d_cfg["data_root"])
    mean = np.load(data_root / "Mean.npy").astype(np.float32)
    std  = np.load(data_root / "Std.npy" ).astype(np.float32)
    std  = np.where(std < 1e-6, 1.0, std)

    # load stage1 model
    model = SkeletonJEPA(cfg["model"])
    ckpt_path = args.ckpt or str(Path(l_cfg["output_dir"]) / "best.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.eval()
    print(f"loaded: {ckpt_path}  epoch={ckpt['epoch']}")

    encoder = model.encoder

    # dataloaders
    train_loader = build_dataloader(
        data_root   = d_cfg["data_root"],
        split       = "train",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],
        batch_size  = 32,
        num_workers = 0,
    )
    val_loader = build_dataloader(
        data_root   = d_cfg["data_root"],
        split       = "val",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],
        batch_size  = 8,
        num_workers = 0,
    )

    # run tests
    test_latent_diversity(encoder, train_loader, device, args.n_batches)
    test_token_diversity(encoder, train_loader, device)
    test_reconstruction(encoder, train_loader, val_loader, device,
                        mean, std, out_dir, epochs=5)

    print("\n── Summary ───────────────────────────────────────")
    print("Test 1 (diversity)   : same-class sim > diff-class sim → encoder separates motions")
    print("Test 2 (temporal)    : adj_token_sim < 0.99 → temporal info preserved")
    print("Test 3 (reconstruct) : GT vs Pred cos > 0.95 → encoder captures posture")
    print(f"\noutputs saved to {out_dir}/")


if __name__ == "__main__":
    main()