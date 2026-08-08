"""
extract_biom.py — Extract per-frame biomechanical features from HumanML3D
--------------------------------------------------------------------------
Output shape per clip: (T, 30)  — one feature vector per frame
Saved as individual .npy files under <out_dir>/per_frame/<name>.npy

Data sources:
    new_joints/     (T, 22, 3)  global absolute positions
    new_joint_vecs/ (T, 263)    root-relative features (vel/rot/foot)

Run:
    python extract_biom.py --data_root /path/to/HumanML3D
    python extract_biom.py --data_root /path/to/HumanML3D --window 5
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────
# SMPL 22-joint indices
# ──────────────────────────────────────────────────────────────
LEFT_IDX  = [1, 4, 7, 10, 13, 16, 18, 20]
RIGHT_IDX = [2, 5, 8, 11, 14, 17, 19, 21]

FEATURE_NAMES = [
    "com_speed",          #  0  root speed (instantaneous)
    "com_lateral_pos",    #  1  pelvis X global
    "com_height",         #  2  pelvis Y (root_height)
    "com_forward_pos",    #  3  pelvis Z global
    "symmetry",           #  4  left-right symmetry (local window)
    "jerk",               #  5  joint jerk magnitude
    "left_contact",       #  6  left foot contact 0/1
    "right_contact",      #  7  right foot contact 0/1
    "double_support",     #  8  both feet on ground 0/1
    "trunk_lateral_lean", #  9  spine3-pelvis X offset
    "trunk_forward_lean", # 10  spine3-pelvis Z offset
    "trunk_rotation",     # 11  root angular velocity
    "head_lateral_pos",   # 12  head X global
    "head_height",        # 13  head Y global
    "left_knee_speed",    # 14
    "right_knee_speed",   # 15
    "left_hip_speed",     # 16
    "right_hip_speed",    # 17
    "spine_speed",        # 18
    "left_knee_rot",      # 19  6D rotation norm
    "right_knee_rot",     # 20
    "left_hip_rot",       # 21
    "right_hip_rot",      # 22
    "spine_rot",          # 23
    "arm_leg_phase",      # 24  left elbow Z - right knee Z
    "mos",                # 25  margin of stability (signed)
    "root_vel_x",         # 26
    "root_vel_z",         # 27
    "mean_joint_speed",   # 28
    "max_joint_speed",    # 29
]

assert len(FEATURE_NAMES) == 30


# ──────────────────────────────────────────────────────────────
# Unpack 263-dim (corrected layout)
# [0]       root_ang_vel  1
# [1:3]     root_lin_vel  2
# [3]       root_height   1
# [4:67]    joint_pos_21  63 = 21x3  root-relative, no pelvis
# [67:193]  joint_rot_21  126= 21x6  root-relative, no pelvis
# [193:259] joint_vel     66 = 22x3  includes pelvis
# [259:263] foot          4
# ──────────────────────────────────────────────────────────────
def unpack_263(motion_raw: np.ndarray) -> dict:
    T = motion_raw.shape[0]
    return {
        "root_ang_vel" : motion_raw[:, 0],
        "root_lin_vel" : motion_raw[:, 1:3],
        "root_height"  : motion_raw[:, 3],
        "joint_rot_21" : motion_raw[:, 67:193].reshape(T, 21, 6),
        "joint_vel"    : motion_raw[:, 193:259].reshape(T, 22, 3),
        "foot"         : motion_raw[:, 259:263],
    }


# ──────────────────────────────────────────────────────────────
# Window-based symmetry: per-frame score using local neighbourhood
# ──────────────────────────────────────────────────────────────
def _window_symmetry(pos: np.ndarray, window: int) -> np.ndarray:
    """
    pos    : (T, 22, 3)
    returns: (T,)  per-frame left-right symmetry error
             lower = more asymmetric
    """
    T      = pos.shape[0]
    half   = window // 2
    mirror = np.array([-1, 1, 1], dtype=np.float32)
    sym    = np.zeros(T, dtype=np.float32)

    for t in range(T):
        s = max(0, t - half)
        e = min(T, t + half + 1)
        left  = pos[s:e, LEFT_IDX]    # (w, 8, 3)
        right = pos[s:e, RIGHT_IDX]   # (w, 8, 3)
        diff  = (left - right * mirror).reshape(e - s, -1)
        sym[t] = np.linalg.norm(diff, axis=-1).mean()

    return sym


# ──────────────────────────────────────────────────────────────
# Per-frame feature extraction
# ──────────────────────────────────────────────────────────────
def extract_biom_per_frame(
    joint_pos_global: np.ndarray,   # (T, 22, 3) from new_joints/
    motion_raw: np.ndarray,          # (T, 263)   denormalised
    window: int = 10,
) -> np.ndarray:
    """
    Returns (T, 30) float32.

    Instantaneous features: computed at each frame independently.
    Window-based features:  local window of ±window//2 frames.
    """
    T = joint_pos_global.shape[0]
    if T < 3:
        return np.zeros((T, len(FEATURE_NAMES)), dtype=np.float32)

    d            = unpack_263(motion_raw)
    root_ang_vel = d["root_ang_vel"]    # (T,)
    root_lin_vel = d["root_lin_vel"]    # (T, 2)
    root_height  = d["root_height"]     # (T,)
    joint_rot_21 = d["joint_rot_21"]    # (T, 21, 6)
    joint_vel    = d["joint_vel"]       # (T, 22, 3)
    foot         = d["foot"]            # (T, 4)

    # pad pelvis rotation placeholder
    zero6     = np.zeros((T, 1, 6), dtype=np.float32)
    joint_rot = np.concatenate([zero6, joint_rot_21], axis=1)  # (T, 22, 6)

    pos    = joint_pos_global           # (T, 22, 3)
    pelvis = pos[:, 0]                  # (T, 3)
    spine3 = pos[:, 9]                  # (T, 3)
    head   = pos[:, 15]                 # (T, 3)

    # joint speed (T, 22)
    joint_speed = np.linalg.norm(joint_vel, axis=-1)

    # jerk: second derivative of joint speed, padded to (T, 22)
    acc  = np.diff(joint_speed, axis=0, prepend=joint_speed[:1])
    jerk = np.diff(acc,         axis=0, prepend=acc[:1])
    jerk_mag = np.abs(jerk).mean(axis=-1)    # (T,)

    # foot contact
    left_contact  = foot[:, :2].any(axis=1).astype(np.float32)
    right_contact = foot[:, 2:].any(axis=1).astype(np.float32)
    double_sup    = left_contact * right_contact

    # margin of stability (signed: + = inside base of support)
    ankle_mid_x = (pos[:, 7, 0] + pos[:, 8, 0]) / 2.0
    mos = pelvis[:, 0] - ankle_mid_x           # (T,)

    # arm-leg phase difference
    arm_leg_phase = pos[:, 18, 2] - pos[:, 5, 2]   # (T,)

    # window-based symmetry
    symmetry = _window_symmetry(pos, window)        # (T,)

    feats = np.stack([
        np.linalg.norm(root_lin_vel, axis=-1),  #  0 com_speed
        pelvis[:, 0],                            #  1 com_lateral_pos
        root_height,                             #  2 com_height
        pelvis[:, 2],                            #  3 com_forward_pos
        symmetry,                                #  4 symmetry
        jerk_mag,                                #  5 jerk
        left_contact,                            #  6 left_contact
        right_contact,                           #  7 right_contact
        double_sup,                              #  8 double_support
        spine3[:, 0] - pelvis[:, 0],             #  9 trunk_lateral_lean
        spine3[:, 2] - pelvis[:, 2],             # 10 trunk_forward_lean
        root_ang_vel,                            # 11 trunk_rotation
        head[:, 0],                              # 12 head_lateral_pos
        head[:, 1],                              # 13 head_height
        joint_speed[:, 4],                       # 14 left_knee_speed
        joint_speed[:, 5],                       # 15 right_knee_speed
        joint_speed[:, 1],                       # 16 left_hip_speed
        joint_speed[:, 2],                       # 17 right_hip_speed
        joint_speed[:, 3],                       # 18 spine_speed
        np.linalg.norm(joint_rot[:, 4], axis=-1),# 19 left_knee_rot
        np.linalg.norm(joint_rot[:, 5], axis=-1),# 20 right_knee_rot
        np.linalg.norm(joint_rot[:, 1], axis=-1),# 21 left_hip_rot
        np.linalg.norm(joint_rot[:, 2], axis=-1),# 22 right_hip_rot
        np.linalg.norm(joint_rot[:, 3], axis=-1),# 23 spine_rot
        arm_leg_phase,                           # 24 arm_leg_phase
        mos,                                     # 25 mos
        root_lin_vel[:, 0],                      # 26 root_vel_x
        root_lin_vel[:, 1],                      # 27 root_vel_z
        joint_speed.mean(axis=-1),               # 28 mean_joint_speed
        joint_speed.max(axis=-1),                # 29 max_joint_speed
    ], axis=-1)   # (T, 30)

    return feats.astype(np.float32)


# ──────────────────────────────────────────────────────────────
# Main extraction loop
# ──────────────────────────────────────────────────────────────
def extract_all(data_root: Path, out_dir: Path, window: int = 10):
    joints_dir = data_root / "new_joints"
    vec_dir    = data_root / "new_joint_vecs"
    text_dir   = data_root / "texts"

    mean = np.load(data_root / "Mean.npy").astype(np.float32)
    std  = np.load(data_root / "Std.npy" ).astype(np.float32)
    std  = np.where(std < 1e-6, 1.0, std)

    splits = {}
    for split in ("train", "val", "test"):
        fp = data_root / f"{split}.txt"
        if fp.exists():
            splits[split] = set(
                l.strip() for l in fp.read_text().splitlines() if l.strip()
            )
    name_to_split = {n: s for s, names in splits.items() for n in names}

    all_npy = sorted(joints_dir.glob("*.npy"))
    print(f"found {len(all_npy)} clips in {joints_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    biom_dir = out_dir / "per_frame"
    biom_dir.mkdir(exist_ok=True)

    all_names, all_splits, all_texts, all_lengths = [], [], [], []

    for npy_path in tqdm(all_npy, desc="extracting per-frame biom"):
        name = npy_path.stem

        joint_pos_global = np.load(npy_path).astype(np.float32)

        vec_path = vec_dir / f"{name}.npy"
        if not vec_path.exists():
            continue

        motion_norm = np.load(vec_path).astype(np.float32)
        motion_raw  = motion_norm * std + mean

        T = min(joint_pos_global.shape[0], motion_raw.shape[0])
        joint_pos_global = joint_pos_global[:T]
        motion_raw       = motion_raw[:T]

        feats = extract_biom_per_frame(joint_pos_global, motion_raw, window)
        # feats shape: (T, 30)

        np.save(biom_dir / f"{name}.npy", feats)

        txt_path = text_dir / f"{name}.txt"
        text = ""
        if txt_path.exists():
            lines = txt_path.read_text().strip().splitlines()
            text  = lines[0].split("#")[0] if lines else ""

        all_names.append(name)
        all_splits.append(name_to_split.get(name, "unknown"))
        all_texts.append(text)
        all_lengths.append(T)

    meta = {
        "feature_names" : FEATURE_NAMES,
        "n_features"    : len(FEATURE_NAMES),
        "n_clips"       : len(all_names),
        "window"        : window,
        "clips"         : [
            {"name": n, "split": s, "text": t, "length": l}
            for n, s, t, l in zip(all_names, all_splits, all_texts, all_lengths)
        ],
    }
    meta_out = out_dir / "biom_meta.json"
    meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print(f"\nsaved {len(all_names)} clips to {biom_dir}/")
    print(f"each file shape: (T, 30)  e.g. 60 frames → (60, 30)")
    print(f"metadata → {meta_out}")

    # quick stats on one example
    example = np.load(biom_dir / f"{all_names[0]}.npy")
    print(f"\nexample clip '{all_names[0]}': shape={example.shape}")
    print(f"  {'feature':25s}  {'min':>8}  {'max':>8}  {'mean':>8}")
    for i, name in enumerate(FEATURE_NAMES):
        col = example[:, i]
        print(f"  {name:25s}  {col.min():>8.3f}  {col.max():>8.3f}  {col.mean():>8.3f}")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_dir",   type=str, default="./biom_features")
    p.add_argument("--window",    type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    args = get_args()
    extract_all(Path(args.data_root), Path(args.out_dir), args.window)