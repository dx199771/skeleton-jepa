"""
vis_baseline.py — Visualise history + predicted future skeleton
---------------------------------------------------------------
Loads baseline checkpoint, runs inference on one val clip,
saves a side-by-side animated GIF:
    left  : history frames (what the model sees)
    middle: ground truth future
    right : predicted future

Run:
    python vis_baseline.py --config config_stage2.yaml \
                           --ckpt runs_stage2/baseline/best_baseline.pt
    python vis_baseline.py --config config_stage2.yaml \
                           --ckpt runs_stage2/baseline/best_baseline.pt \
                           --clip 000001
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from dataloader_stage2 import Stage2Dataset
from main_onlyprdict import BaselineModel


# ──────────────────────────────────────────────────────────────
# SMPL definitions (same as test_skeleton_vis.py)
# ──────────────────────────────────────────────────────────────
SMPL_BONES = [
    (0, 1), (1, 4), (4, 7),  (7, 10),
    (0, 2), (2, 5), (5, 8),  (8, 11),
    (0, 3), (3, 6), (6, 9),
    (9, 12), (12, 15),
    (9, 13), (13, 16), (16, 18), (18, 20),
    (9, 14), (14, 17), (17, 19), (19, 21),
]
LEFT_JOINTS  = {1, 4, 7, 10, 13, 16, 18, 20}
RIGHT_JOINTS = {2, 5, 8, 11, 14, 17, 19, 21}

def joint_color(j):
    if j in LEFT_JOINTS:  return "#4C9BE8"
    if j in RIGHT_JOINTS: return "#E8654C"
    return "#888888"


# ──────────────────────────────────────────────────────────────
# Convert (T, 263) normalised features → (T, 22, 3) global joints
# Reconstructs pelvis trajectory by integrating root velocity
# ──────────────────────────────────────────────────────────────
def motion_to_joints(motion_norm, mean, std):
    """
    motion_norm : (T, 263)  normalised
    returns     : (T, 22, 3) global absolute joint positions
    """
    motion = motion_norm * std + mean             # denormalise  (T, 263)
    T = motion.shape[0]

    root_lin_vel = motion[:, 1:3]                 # (T, 2)  XZ velocity
    root_height  = motion[:, 3]                   # (T,)
    joint_pos_21 = motion[:, 4:67].reshape(T, 21, 3)  # (T, 21, 3) root-relative

    # integrate XZ velocity to get pelvis trajectory
    dt      = 1.0 / 20.0
    root_xz = np.cumsum(root_lin_vel * dt, axis=0)    # (T, 2)
    root_xyz = np.stack(
        [root_xz[:, 0], root_height, root_xz[:, 1]], axis=-1
    )   # (T, 3)

    # absolute positions
    joints_global = joint_pos_21 + root_xyz[:, None, :]  # (T, 21, 3)
    joints = np.concatenate(
        [root_xyz[:, None, :], joints_global], axis=1
    )   # (T, 22, 3)

    return joints.astype(np.float32)


# ──────────────────────────────────────────────────────────────
# Draw one skeleton frame onto a 3D axis
# ──────────────────────────────────────────────────────────────
def draw_skeleton(ax, joints, title="", bone_color="#555555"):
    """joints : (22, 3)"""
    ax.cla()
    ax.set_title(title, fontsize=8, pad=2)

    for (p, c) in SMPL_BONES:
        ax.plot(
            [joints[p, 0], joints[c, 0]],
            [joints[p, 2], joints[c, 2]],
            [joints[p, 1], joints[c, 1]],
            color=bone_color, linewidth=1.6, alpha=0.8,
        )
    for j in range(22):
        ax.scatter(
            joints[j, 0], joints[j, 2], joints[j, 1],
            c=joint_color(j), s=20, zorder=5, depthshade=False,
        )

    # centre on pelvis
    cx, cz, cy = joints[0, 0], joints[0, 2], joints[0, 1]
    r = 1.0
    ax.set_xlim(cx - r, cx + r)
    ax.set_ylim(cz - r, cz + r)
    ax.set_zlim(cy - r, cy + r)
    ax.set_xlabel("X", fontsize=5)
    ax.set_ylabel("Z", fontsize=5)
    ax.set_zlabel("Y", fontsize=5)
    ax.tick_params(labelsize=5)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",  type=str, required=True)
    p.add_argument("--ckpt",    type=str, default=None)
    p.add_argument("--clip",    type=str, default=None,
                   help="clip name e.g. 000001 (default: random from val)")
    p.add_argument("--split",   type=str, default="train")
    p.add_argument("--out_dir", type=str, default="./vis_baseline")
    return p.parse_args()


@torch.no_grad()
def main():
    args   = get_args()
    cfg    = yaml.safe_load(open(args.config))
    d_cfg  = cfg["data"]
    m_cfg  = cfg["model"]
    l_cfg  = cfg["log"]

    device = (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"device : {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # normalisation stats
    data_root = Path(d_cfg["data_root"])
    mean = np.load(data_root / "Mean.npy").astype(np.float32)
    std  = np.load(data_root / "Std.npy" ).astype(np.float32)
    std  = np.where(std < 1e-6, 1.0, std)

    # load model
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

    ckpt_path = args.ckpt or str(
        Path(l_cfg["output_dir"]) / "baseline" / "best_baseline.pt"
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded: {ckpt_path}  (epoch {ckpt['epoch']})")

    # dataset
    dataset = Stage2Dataset(
        data_root      = d_cfg["data_root"],
        biom_root      = d_cfg["biom_root"],
        split          = args.split,
        history_frames = d_cfg["history_frames"],
        future_frames  = d_cfg["future_frames"],
        stride         = d_cfg["future_frames"],
    )

    # pick sample
    if args.clip:
        indices = [i for i, (n, _) in enumerate(dataset.samples)
                   if n == args.clip]
        if not indices:
            print(f"clip '{args.clip}' not found"); return
        idx = indices[0]
    else:
        import random
        idx = random.randint(0, len(dataset) - 1)

    sample = dataset[idx]
    name   = sample["name"]
    print(f"clip: {name}")

    history_norm = sample["history_motion"].numpy()   # (H, 263)
    future_norm  = sample["future_motion"].numpy()    # (F, 263)

    # run model
    history_t = torch.from_numpy(history_norm).unsqueeze(0).to(device)
    pred_norm  = model(history_t).squeeze(0).cpu().numpy()            # (F, 263)

    # convert to joint positions
    H = history_norm.shape[0]
    F = future_norm.shape[0]

    history_joints = motion_to_joints(history_norm, mean, std)  # (H, 22, 3)
    gt_joints      = motion_to_joints(future_norm,  mean, std)  # (F, 22, 3)
    pred_joints    = motion_to_joints(pred_norm,    mean, std)  # (F, 22, 3)

    # print motion magnitude stats
    print(f"\nMotion magnitude:")
    print(f"  history std : {history_norm.std():.4f}")
    print(f"  GT future std  : {future_norm.std():.4f}")
    print(f"  Pred future std: {pred_norm.std():.4f}")
    print(f"  std ratio (pred/gt): {pred_norm.std() / (future_norm.std() + 1e-6):.3f}")

    gt_vel   = np.diff(future_norm, axis=0).std()
    pred_vel = np.diff(pred_norm,   axis=0).std()
    print(f"  GT vel std  : {gt_vel:.4f}")
    print(f"  Pred vel std: {pred_vel:.4f}")

    # ── animated GIF: history | GT future | predicted future ──
    fig = plt.figure(figsize=(13, 5))
    ax_hist = fig.add_subplot(1, 3, 1, projection="3d")
    ax_gt   = fig.add_subplot(1, 3, 2, projection="3d")
    ax_pred = fig.add_subplot(1, 3, 3, projection="3d")

    # animate future frames (F frames)
    # history shows last frame frozen, future animates
    def update(t):
        # history: show last frame (frozen)
        draw_skeleton(ax_hist, history_joints[-1],
                      title=f"History (last frame)\n{H} frames input",
                      bone_color="#555555")

        # GT future
        draw_skeleton(ax_gt, gt_joints[t],
                      title=f"GT Future  t={t+1}/{F}",
                      bone_color="#2EA043")

        # predicted future
        draw_skeleton(ax_pred, pred_joints[t],
                      title=f"Predicted  t={t+1}/{F}",
                      bone_color="#E8654C")

        fig.suptitle(
            f"clip: {name}  |  "
            f"pred_std={pred_norm.std():.3f}  gt_std={future_norm.std():.3f}  "
            f"ratio={pred_norm.std()/(future_norm.std()+1e-6):.2f}",
            fontsize=8,
        )

    anim = FuncAnimation(fig, update, frames=F, interval=100, blit=False)

    gif_path = out_dir / f"{name}_history_gt_pred.gif"
    anim.save(str(gif_path), writer="pillow", fps=10, dpi=90)
    plt.close(fig)
    print(f"\nsaved GIF -> {gif_path}")

    # ── static PNG: key frames ────────────────────────────────
    key_frames = [0, F // 4, F // 2, 3 * F // 4, F - 1]
    fig2, axes = plt.subplots(
        3, len(key_frames),
        figsize=(3.5 * len(key_frames), 12),
        subplot_kw={"projection": "3d"},
    )

    row_labels = ["History (last frame)", "GT Future", "Predicted"]
    for col, fi in enumerate(key_frames):
        draw_skeleton(axes[0, col], history_joints[-1],
                      title=f"t={fi}" if col == 0 else f"t={fi}",
                      bone_color="#555555")
        draw_skeleton(axes[1, col], gt_joints[fi],
                      bone_color="#2EA043")
        draw_skeleton(axes[2, col], pred_joints[fi],
                      bone_color="#E8654C")

    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=9, labelpad=10)

    fig2.suptitle(
        f"clip: {name}\n"
        f"Row 1: History last frame  |  Row 2: GT Future (green)  |  Row 3: Predicted (coral)\n"
        f"pred/gt std ratio = {pred_norm.std()/(future_norm.std()+1e-6):.2f}  "
        f"(> 0.5 = healthy,  < 0.3 = collapse)",
        fontsize=9,
    )
    plt.tight_layout()

    png_path = out_dir / f"{name}_static.png"
    fig2.savefig(str(png_path), dpi=110, bbox_inches="tight")
    plt.close(fig2)
    print(f"saved PNG -> {png_path}")


if __name__ == "__main__":
    main()