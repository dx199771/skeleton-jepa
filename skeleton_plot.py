"""
test_skeleton_vis.py — Verify SMPL joint indices and bone connections
---------------------------------------------------------------------
Uses new_joints/ (global absolute 3D positions) for visualisation.
new_joint_vecs/ (263-dim) is for training only — joint_pos there is
root-relative so pelvis is always at origin, not useful for vis.

Run:
    python test_skeleton_vis.py --data_root /path/to/HumanML3D
    python test_skeleton_vis.py --data_root /path/to/HumanML3D --frame 10
    python test_skeleton_vis.py --data_root /path/to/HumanML3D --clip 000100
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401


# ──────────────────────────────────────────────────────────────
# Authoritative SMPL 22-joint definitions
# ──────────────────────────────────────────────────────────────
JOINT_NAMES = [
    "pelvis",         #  0  root
    "left_hip",       #  1
    "right_hip",      #  2
    "spine1",         #  3
    "left_knee",      #  4
    "right_knee",     #  5
    "spine2",         #  6
    "left_ankle",     #  7
    "right_ankle",    #  8
    "spine3",         #  9
    "left_foot",      # 10
    "right_foot",     # 11
    "neck",           # 12
    "left_collar",    # 13
    "right_collar",   # 14
    "head",           # 15
    "left_shoulder",  # 16
    "right_shoulder", # 17
    "left_elbow",     # 18
    "right_elbow",    # 19
    "left_wrist",     # 20
    "right_wrist",    # 21
]

SMPL_BONES = [
    (0, 1), (1, 4), (4, 7),  (7, 10),          # left leg
    (0, 2), (2, 5), (5, 8),  (8, 11),          # right leg
    (0, 3), (3, 6), (6, 9),                    # spine
    (9, 12), (12, 15),                          # neck -> head
    (9, 13), (13, 16), (16, 18), (18, 20),     # left arm
    (9, 14), (14, 17), (17, 19), (19, 21),     # right arm
]

LEFT_JOINTS  = {1, 4, 7, 10, 13, 16, 18, 20}
RIGHT_JOINTS = {2, 5, 8, 11, 14, 17, 19, 21}


def joint_color(j):
    if j in LEFT_JOINTS:  return "#4C9BE8"
    if j in RIGHT_JOINTS: return "#E8654C"
    return "#888888"


# ──────────────────────────────────────────────────────────────
# Drawing
# HumanML3D axes: X=lateral, Y=vertical(up), Z=sagittal
# matplotlib 3D:  plot(X, Z, Y) — Y becomes the vertical display axis
# ──────────────────────────────────────────────────────────────
def draw_frame(ax, joints, title="", frame_idx=0):
    """
    joints : (22, 3)  global absolute XYZ from new_joints/
    """
    ax.cla()
    ax.set_title(title, fontsize=8, pad=3)

    # draw bones
    for (p, c) in SMPL_BONES:
        ax.plot(
            [joints[p, 0], joints[c, 0]],   # X lateral
            [joints[p, 2], joints[c, 2]],   # Z sagittal → matplotlib y
            [joints[p, 1], joints[c, 1]],   # Y height   → matplotlib z
            color="#555555", linewidth=1.8, alpha=0.75,
        )

    # draw joints with index + name labels
    for j in range(22):
        col = joint_color(j)
        ax.scatter(joints[j, 0], joints[j, 2], joints[j, 1],
                   c=col, s=45, zorder=5, depthshade=False)
        ax.text(
            joints[j, 0], joints[j, 2], joints[j, 1],
            f" {j}:{JOINT_NAMES[j]}",
            fontsize=4.5, color=col,
        )

    # centre axes on pelvis
    cx = joints[0, 0]   # pelvis X
    cy = joints[0, 2]   # pelvis Z → matplotlib y
    cz = joints[0, 1]   # pelvis Y → matplotlib z (height)
    r  = 1.1
    ax.set_xlim(cx - r, cx + r)
    ax.set_ylim(cy - r, cy + r)
    ax.set_zlim(cz - r, cz + r)
    ax.set_xlabel("X (lateral)",  fontsize=7)
    ax.set_ylabel("Z (sagittal)", fontsize=7)
    ax.set_zlabel("Y (height)",   fontsize=7)

    # sanity annotation
    head_y   = joints[15, 1]
    pelvis_y = joints[0,  1]
    foot_y   = min(joints[10, 1], joints[11, 1])
    ax.text2D(0.02, 0.98,
              f"head Y={head_y:.2f}  pelvis Y={pelvis_y:.2f}  foot Y={foot_y:.2f}",
              transform=ax.transAxes, fontsize=6, va="top",
              color="green" if head_y > pelvis_y > foot_y else "red")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--clip",  type=str, default="000001")
    p.add_argument("--frame", type=int, default=0,
                   help="frame index to visualise (default 0)")
    p.add_argument("--n_frames", type=int, default=4,
                   help="number of evenly-spaced frames to show (default 4)")
    p.add_argument("--out", type=str, default="skeleton_test.png")
    args = p.parse_args()

    data_root   = Path(args.data_root)
    joints_path = data_root / "new_joints" / f"{args.clip}.npy"

    if not joints_path.exists():
        print(f"ERROR: {joints_path} not found")
        return

    joints_seq = np.load(joints_path)    # (T, 22, 3)
    T = joints_seq.shape[0]
    print(f"clip={args.clip}  shape={joints_seq.shape}  {T} frames @ 20fps = {T/20:.1f}s")

    # pick frames to show
    if args.n_frames == 1:
        frame_indices = [min(args.frame, T - 1)]
    else:
        frame_indices = [int(i * (T - 1) / (args.n_frames - 1))
                         for i in range(args.n_frames)]

    # ── plot ──────────────────────────────────────────────────
    fig = plt.figure(figsize=(5 * len(frame_indices), 5.5))
    for col, fi in enumerate(frame_indices):
        ax = fig.add_subplot(1, len(frame_indices), col + 1, projection="3d")
        draw_frame(ax, joints_seq[fi],
                   title=f"frame {fi}/{T-1}",
                   frame_idx=fi)

    fig.suptitle(
        f"Skeleton visualisation — clip {args.clip}\n"
        f"Blue=left  Coral=right  Grey=mid\n"
        f"Axes: X=lateral  Z=sagittal(forward)  Y=height(up)",
        fontsize=8, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(args.out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {args.out}")

    # ── print joint table ─────────────────────────────────────
    fi = frame_indices[0]
    j  = joints_seq[fi]
    print(f"\nJoint positions at frame {fi}:")
    print(f"  {'idx':>3}  {'side'}  {'name':<20}  {'X':>7}  {'Y(up)':>7}  {'Z':>7}")
    for i in range(22):
        side = ("L" if i in LEFT_JOINTS else
                "R" if i in RIGHT_JOINTS else "M")
        print(f"  {i:>3}  [{side}]  {JOINT_NAMES[i]:<20}  "
              f"{j[i,0]:>7.3f}  {j[i,1]:>7.3f}  {j[i,2]:>7.3f}")

    # ── sanity checks ─────────────────────────────────────────
    print("\nSanity checks (frame 0):")
    j0 = joints_seq[0]
    checks = [
        ("head above pelvis",    j0[15, 1] > j0[0, 1]),
        ("pelvis above feet",    j0[0,  1] > min(j0[10,1], j0[11,1])),
        ("left hip left of right hip",  j0[1, 0] < j0[2, 0]),
        ("left knee left of right knee",j0[4, 0] < j0[5, 0]),
        ("neck above pelvis",    j0[12, 1] > j0[0, 1]),
    ]
    all_ok = True
    for desc, ok in checks:
        print(f"  {'✅' if ok else '❌'}  {desc}")
        if not ok:
            all_ok = False
    print(f"\n{'All checks passed ✅' if all_ok else 'Some checks failed ❌ — review joint indices'}")


if __name__ == "__main__":
    main()