"""
vis_baseline.py — Single panel: history → GT+pred side-by-side continuation
-----------------------------------------------------------------------------
One 3D panel, continuous playback:
    frames 0..H-1   : history skeleton (grey)
    frames H..H+F-1 : GT (green) and prediction (coral) overlaid together

Run:
    python vis_baseline.py --config config_stage2.yaml \
                           --ckpt runs_stage2/baseline/best_baseline.pt
    python vis_baseline.py --config config_stage2.yaml --clip 000001
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

from dataloader_stage2 import Stage2Dataset
from main_onlyprdict import BaselineModel


# ──────────────────────────────────────────────────────────────
# SMPL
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


# ──────────────────────────────────────────────────────────────
# 263-dim → world-space joints
# ──────────────────────────────────────────────────────────────
def to_world(motion_norm, mean, std, xz0=(0.,0.), h0=0.):
    motion = motion_norm * std + mean
    T = motion.shape[0]
    rot_vel = motion[:, 0]
    lin_vel = motion[:, 1:3]
    height  = motion[:, 3]
    pos21   = motion[:, 4:67].reshape(T, 21, 3)

    heading = h0 + 2.0 * np.cumsum(rot_vel)
    c, s = np.cos(heading), np.sin(heading)

    # rotate local XZ velocity into world frame
    vx = c * lin_vel[:,0] - s * lin_vel[:,1]
    vz = s * lin_vel[:,0] + c * lin_vel[:,1]
    root_xz = np.array(xz0, np.float32) + np.cumsum(
        np.stack([vx, vz], axis=-1), axis=0)
    root_xyz = np.stack([root_xz[:,0], height, root_xz[:,1]], axis=-1)

    # rotate joint local XZ into world frame
    jx = c[:,None]*pos21[:,:,0] - s[:,None]*pos21[:,:,2]
    jz = s[:,None]*pos21[:,:,0] + c[:,None]*pos21[:,:,2]
    j21 = pos21.copy()
    j21[:,:,0] = jx + root_xyz[:,None,0]
    j21[:,:,2] = jz + root_xyz[:,None,2]

    joints = np.concatenate([root_xyz[:,None,:], j21], axis=1)
    return joints.astype(np.float32), float(heading[-1])


# ──────────────────────────────────────────────────────────────
# Draw one skeleton onto ax (does NOT cla)
# ──────────────────────────────────────────────────────────────
def draw(ax, joints, bone_col, alpha=1.0, lw=1.5, js=18):
    for p,c in SMPL_BONES:
        ax.plot([joints[p,0],joints[c,0]],
                [joints[p,2],joints[c,2]],
                [joints[p,1],joints[c,1]],
                color=bone_col, lw=lw, alpha=alpha)
    for j in range(22):
        ax.scatter(joints[j,0], joints[j,2], joints[j,1],
                   c=jcol(j), s=js, zorder=5,
                   depthshade=False, alpha=alpha)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",  type=str, required=True)
    p.add_argument("--ckpt",    type=str, default=None)
    p.add_argument("--clip",    type=str, default=None)
    p.add_argument("--split",   type=str, default="val")
    p.add_argument("--out_dir", type=str, default="./vis_baseline")
    p.add_argument("--fps",     type=int, default=10)
    return p.parse_args()


@torch.no_grad()
def main():
    args  = get_args()
    cfg   = yaml.safe_load(open(args.config))
    d_cfg = cfg["data"]; m_cfg = cfg["model"]; l_cfg = cfg["log"]

    device = ("cuda" if torch.cuda.is_available() else
               "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_root = Path(d_cfg["data_root"])
    mean = np.load(data_root/"Mean.npy").astype(np.float32)
    std  = np.load(data_root/"Std.npy" ).astype(np.float32)
    std  = np.where(std < 1e-6, 1.0, std)

    encoder_cfg = dict(input_dim=263, patch_size=m_cfg["patch_size"],
                       d_model=m_cfg["d_model"], nhead=m_cfg["nhead"],
                       num_layers=m_cfg["enc_layers"])
    model = BaselineModel(
        encoder_cfg=encoder_cfg, n_future=d_cfg["future_frames"],
        pred_dim=m_cfg["pred_dim"], pred_nhead=m_cfg["pred_nhead"],
        pred_layers=m_cfg["pred_layers"],
    ).to(device)

    ckpt_path = args.ckpt or str(
        Path(l_cfg["output_dir"]) / "baseline" / "best_baseline.pt"
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded: {ckpt_path}  epoch={ckpt['epoch']}")

    dataset = Stage2Dataset(
        data_root=d_cfg["data_root"], biom_root=d_cfg["biom_root"],
        split=args.split,
        history_frames=d_cfg["history_frames"],
        future_frames=d_cfg["future_frames"],
        stride=d_cfg["future_frames"],
    )

    if args.clip:
        idxs = [i for i,(n,_) in enumerate(dataset.samples) if n==args.clip]
        if not idxs: print(f"clip {args.clip} not found"); return
        idx = idxs[0]
    else:
        idx = random.randint(0, len(dataset)-1)

    sample  = dataset[idx]
    name    = sample["name"]
    hist    = sample["history_motion"].numpy()   # (H, 263)
    fut_gt  = sample["future_motion"].numpy()    # (F, 263)

    # inference
    hist_t   = torch.from_numpy(hist).unsqueeze(0).to(device)
    fut_pred = model(hist_t).squeeze(0).cpu().numpy()   # (F, 263)

    H, F = hist.shape[0], fut_gt.shape[0]

    # convert to world joints
    hist_j,   h1   = to_world(hist,     mean, std)
    last_xz         = (hist_j[-1,0,0], hist_j[-1,0,2])
    gt_j,     _    = to_world(fut_gt,   mean, std, last_xz, h1)
    pred_j,   _    = to_world(fut_pred, mean, std, last_xz, h1)

    # full sequences for camera bounds
    all_pts = np.concatenate([
        hist_j.reshape(-1,3),
        gt_j.reshape(-1,3),
        pred_j.reshape(-1,3),
    ], axis=0)
    cx = (all_pts[:,0].min()+all_pts[:,0].max())/2
    cy = (all_pts[:,1].min()+all_pts[:,1].max())/2
    cz = (all_pts[:,2].min()+all_pts[:,2].max())/2
    r  = max(all_pts[:,0].max()-all_pts[:,0].min(),
             all_pts[:,1].max()-all_pts[:,1].min(),
             all_pts[:,2].max()-all_pts[:,2].min())/2
    r  = max(r+0.15, 0.9)

    # stats
    vgt   = np.diff(fut_gt,   axis=0).std()
    vpred = np.diff(fut_pred, axis=0).std()
    ratio = fut_pred.std() / (fut_gt.std()+1e-6)
    print(f"clip: {name}")
    print(f"  std ratio  (pred/gt): {ratio:.3f}")
    print(f"  vel std GT  : {vgt:.4f}")
    print(f"  vel std pred: {vpred:.4f}")

    # ── animation ──────────────────────────────────────────────
    fig = plt.figure(figsize=(6.5, 6.5))
    ax  = fig.add_subplot(111, projection="3d")

    legend = [
        mpatches.Patch(color="#999999", label=f"history ({H} frames)"),
        mpatches.Patch(color="#2EA043", label=f"GT future ({F} frames)"),
        mpatches.Patch(color="#E8654C", label="predicted future", alpha=0.7),
    ]
    fig.legend(handles=legend, loc="upper right", fontsize=8, framealpha=0.8)

    T_total = H + F

    def update(t):
        ax.cla()

        if t < H:
            # ── history phase: only current frame ─────────────
            draw(ax, hist_j[t], "#999999", alpha=1.0, lw=1.8, js=20)
            ax.set_title(f"clip: {name}   history  {t+1}/{H}", fontsize=9)

        else:
            # ── future phase: GT + pred current frame only ────
            fi = t - H

            # last history frame as faded context
            draw(ax, hist_j[-1], "#cccccc", alpha=0.25, lw=1.0, js=8)

            # GT current frame
            draw(ax, gt_j[fi],   "#2EA043", alpha=1.0, lw=2.0, js=22)

            # pred current frame
            draw(ax, pred_j[fi], "#E8654C", alpha=0.85, lw=2.0, js=22)

            ax.set_title(
                f"clip: {name}   future  {fi+1}/{F}\n"
                f"green=GT  coral=pred  ratio={ratio:.2f}  vel_pred={vpred:.4f}",
                fontsize=8,
            )

        ax.set_xlim(cx-r, cx+r)
        ax.set_ylim(cz-r, cz+r)
        ax.set_zlim(cy-r, cy+r)
        ax.set_xlabel("X", fontsize=5)
        ax.set_ylabel("Z", fontsize=5)
        ax.set_zlabel("Y", fontsize=5)
        ax.tick_params(labelsize=5)

    anim = FuncAnimation(fig, update, frames=T_total,
                         interval=1000//args.fps, blit=False)

    gif_path = out_dir / f"{name}_vis.gif"
    anim.save(str(gif_path), writer="pillow", fps=args.fps, dpi=100)
    plt.close(fig)
    print(f"saved -> {gif_path}")


if __name__ == "__main__":
    main()