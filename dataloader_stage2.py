"""
dataloader_stage2.py — Stage 2 DataLoader
------------------------------------------
Each sample:
    history_motion : (H, 263)   normalised skeleton  (encoder input)
    biom_cond      : (C,)       high-semantic biom condition (control signal)
    future_motion  : (F, 263)   future skeleton      (prediction target)

H = history_frames  default 32 (must be divisible by patch_size=4)
F = future_frames   default 30
C = 7 high-semantic biom features
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ──────────────────────────────────────────────────────────────
# High-semantic biom condition features (indices into 30-dim)
# ──────────────────────────────────────────────────────────────
COND_INDICES = [4, 5, 8, 9, 10, 24, 25]
COND_NAMES   = [
    "symmetry",
    "jerk",
    "double_support",
    "trunk_lateral_lean",
    "trunk_forward_lean",
    "arm_leg_phase",
    "mos",
]
N_COND = len(COND_INDICES)   # 7


class Stage2Dataset(Dataset):
    """
    Sliding-window dataset for stage-2 training.

    Sample layout (one window of length H+F):
        history  [start : start+H]       skeleton (H, 263)   → encoder input
        future   [start+H : start+H+F]   skeleton (F, 263)   → prediction target
        cond     mean biom of future window               (C,) → control signal

    Args:
        data_root     : HumanML3D root
        biom_root     : dir containing per_frame/<name>.npy  (T, 30)
        split         : train / val / test
        history_frames: H  must be divisible by patch_size (default 32)
        future_frames : F  (default 30)
        stride        : sliding window step
        min_length    : skip clips shorter than this
    """

    def __init__(
        self,
        data_root,
        biom_root,
        split          = "train",
        history_frames = 32,
        future_frames  = 30,
        stride         = 10,
        min_length     = 64,
    ):
        super().__init__()
        self.data_root      = Path(data_root)
        self.biom_root      = Path(biom_root) / "per_frame"
        self.history_frames = history_frames
        self.future_frames  = future_frames
        self.window         = history_frames + future_frames

        # normalisation stats
        self.mean = np.load(self.data_root / "Mean.npy").astype(np.float32)
        self.std  = np.load(self.data_root / "Std.npy" ).astype(np.float32)
        self.std  = np.where(self.std < 1e-6, 1.0, self.std)

        # load split list
        with open(self.data_root / f"{split}.txt") as f:
            names = [l.strip() for l in f if l.strip()]

        # build sliding-window index
        self.samples      = []
        self.motion_cache = {}
        self.biom_cache   = {}

        for name in names:
            vec_path  = self.data_root / "new_joint_vecs" / f"{name}.npy"
            biom_path = self.biom_root / f"{name}.npy"
            if not vec_path.exists() or not biom_path.exists():
                continue
            T = np.load(vec_path, mmap_mode="r").shape[0]
            if T < min_length:
                continue
            for start in range(0, T - self.window + 1, stride):
                self.samples.append((name, start))

        print(f"[Stage2Dataset] split={split}  windows={len(self.samples)}")

    def _load_motion(self, name):
        if name not in self.motion_cache:
            path   = self.data_root / "new_joint_vecs" / f"{name}.npy"
            motion = np.load(path).astype(np.float32)
            motion = (motion - self.mean) / self.std
            self.motion_cache[name] = motion
        return self.motion_cache[name]

    def _load_biom(self, name):
        if name not in self.biom_cache:
            biom = np.load(self.biom_root / f"{name}.npy").astype(np.float32)
            self.biom_cache[name] = biom
        return self.biom_cache[name]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name, start = self.samples[idx]
        H = self.history_frames
        F = self.future_frames

        motion = self._load_motion(name)    # (T, 263)
        biom   = self._load_biom(name)      # (T, 30)

        # history skeleton → encoder input
        history_motion = motion[start : start + H]            # (H, 263)

        # future skeleton → prediction target
        future_motion  = motion[start + H : start + H + F]   # (F, 263)

        # biom condition = mean of future window high-semantic features
        future_biom    = biom[start + H : start + H + F]     # (F, 30)
        biom_cond      = future_biom[:, COND_INDICES].mean(axis=0)  # (C,)

        return {
            "history_motion": torch.from_numpy(history_motion),  # (H, 263)
            "biom_cond"     : torch.from_numpy(biom_cond),       # (C,)
            "future_motion" : torch.from_numpy(future_motion),   # (F, 263)
            "name"          : name,
        }


def build_stage2_dataloader(
    data_root,
    biom_root,
    split          = "train",
    history_frames = 32,
    future_frames  = 30,
    stride         = 10,
    batch_size     = 32,
    num_workers    = 4,
):
    dataset = Stage2Dataset(
        data_root      = data_root,
        biom_root      = biom_root,
        split          = split,
        history_frames = history_frames,
        future_frames  = future_frames,
        stride         = stride,
    )
    return DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = (split == "train"),
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = (split == "train"),
    )


if __name__ == "__main__":
    import sys
    loader = build_stage2_dataloader(
        data_root  = sys.argv[1],
        biom_root  = sys.argv[2],
        batch_size = 4,
        num_workers= 0,
    )
    batch = next(iter(loader))
    print("history_motion :", batch["history_motion"].shape)  # (4, 32, 263)
    print("biom_cond      :", batch["biom_cond"].shape)       # (4, 7)
    print("future_motion  :", batch["future_motion"].shape)   # (4, 30, 263)