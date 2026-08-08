"""
HumanML3D Skeleton DataLoader
------------------------------
Supports two input formats via `input_type`:

    "feat263"  : (T, 263)  normalised HumanML3D features  [default]
                 includes joint pos/vel/rot + foot contact
                 already a high-level physical representation

    "joints3d" : (T, 22, 3) → flattened to (T, 66)
                 raw 3D joint positions from new_joints/
                 more redundant, closer to raw perception
                 better for testing JEPA's "learn from scratch" value

Usage:
    loader = build_dataloader(data_root, input_type="feat263")   # default
    loader = build_dataloader(data_root, input_type="joints3d")  # raw joints
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ──────────────────────────────────────────────────────────────
# Text parser
# ──────────────────────────────────────────────────────────────
def parse_text_file(txt_path):
    sentences = []
    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sentence = line.split("#")[0]
            sentences.append(sentence)
    return sentences


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────
class HumanML3DDataset(Dataset):
    """
    Sliding-window dataset over HumanML3D motion clips.

    Args:
        data_root   : path to HumanML3D root
        split       : "train" | "val" | "test"
        window_size : frames per sample
        stride      : sliding window step
        min_length  : skip clips shorter than this
        input_type  : "feat263" | "joints3d"
                      feat263  → (T, 263) normalised features
                      joints3d → (T, 66)  raw 3D joint positions (22×3)
    """

    INPUT_TYPES = ("feat263", "joints3d")
    INPUT_DIMS  = {"feat263": 263, "joints3d": 66}

    def __init__(
        self,
        data_root,
        split       = "train",
        window_size = 60,
        stride      = 20,
        min_length  = 40,
        input_type  = "feat263",
    ):
        super().__init__()
        assert input_type in self.INPUT_TYPES, \
            f"input_type must be one of {self.INPUT_TYPES}, got '{input_type}'"

        self.data_root  = Path(data_root)
        self.window_size = window_size
        self.stride      = stride
        self.input_type  = input_type
        self.input_dim   = self.INPUT_DIMS[input_type]

        # ── normalisation stats ───────────────────────────────
        if input_type == "feat263":
            self.mean = np.load(self.data_root / "Mean.npy").astype(np.float32)
            self.std  = np.load(self.data_root / "Std.npy" ).astype(np.float32)
            self.std  = np.where(self.std < 1e-6, 1.0, self.std)
            self._data_dir = self.data_root / "new_joint_vecs"

        elif input_type == "joints3d":
            # compute per-dim mean/std from new_joints/ on the fly
            # or load cached stats if available
            stats_path = self.data_root / "joints3d_stats.npz"
            if stats_path.exists():
                stats     = np.load(stats_path)
                self.mean = stats["mean"].astype(np.float32)   # (66,)
                self.std  = stats["std"].astype(np.float32)    # (66,)
            else:
                print("[HumanML3DDataset] computing joints3d normalisation stats ...")
                self.mean, self.std = self._compute_joints3d_stats(
                    self.data_root / "new_joints"
                )
                np.savez(stats_path, mean=self.mean, std=self.std)
                print(f"  stats saved -> {stats_path}")
            self.std      = np.where(self.std < 1e-6, 1.0, self.std)
            self._data_dir = self.data_root / "new_joints"

        # ── clip list ─────────────────────────────────────────
        with open(self.data_root / f"{split}.txt") as f:
            names = [l.strip() for l in f if l.strip()]

        # ── sliding-window index ──────────────────────────────
        self.samples    = []
        self.clip_cache = {}

        for name in names:
            npy_path = self._data_dir / f"{name}.npy"
            if not npy_path.exists():
                continue
            T = np.load(npy_path, mmap_mode="r").shape[0]
            if T < min_length:
                continue
            if T <= window_size:
                self.samples.append((name, 0, T))
            else:
                for start in range(0, T - window_size + 1, stride):
                    self.samples.append((name, start, window_size))

        print(f"[HumanML3DDataset] split={split}  "
              f"input={input_type}({self.input_dim}d)  "
              f"clips={len(names)}  windows={len(self.samples)}")

    # ── static: compute joints3d stats ───────────────────────
    @staticmethod
    def _compute_joints3d_stats(joints_dir):
        """Compute (mean, std) over all clips in new_joints/."""
        all_data = []
        for npy in sorted(Path(joints_dir).glob("*.npy")):
            j = np.load(npy).astype(np.float32)   # (T, 22, 3)
            all_data.append(j.reshape(-1, 66))
        all_data = np.concatenate(all_data, axis=0)   # (N, 66)
        return all_data.mean(axis=0), all_data.std(axis=0)

    # ── load one clip ─────────────────────────────────────────
    def _load_clip(self, name):
        if name not in self.clip_cache:
            path = self._data_dir / f"{name}.npy"
            data = np.load(path).astype(np.float32)

            if self.input_type == "feat263":
                # (T, 263) → normalise
                data = (data - self.mean) / self.std

            elif self.input_type == "joints3d":
                # (T, 22, 3) → flatten → normalise
                T = data.shape[0]
                data = data.reshape(T, 66)
                data = (data - self.mean) / self.std

            self.clip_cache[name] = data
        return self.clip_cache[name]

    def _load_text(self, name):
        txt_path = self.data_root / "texts" / f"{name}.txt"
        if not txt_path.exists():
            return ""
        sentences = parse_text_file(txt_path)
        return random.choice(sentences) if sentences else ""

    # ── Dataset interface ─────────────────────────────────────
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name, start, length = self.samples[idx]
        data   = self._load_clip(name)              # (T, D)
        window = data[start : start + length]       # (length, D)

        if length < self.window_size:
            pad    = np.zeros(
                (self.window_size - length, self.input_dim), dtype=np.float32
            )
            window = np.concatenate([window, pad], axis=0)

        text = self._load_text(name)

        return {
            "motion" : torch.from_numpy(window),   # (window_size, D)
            "text"   : text,
            "name"   : name,
            "length" : length,
        }

    def denorm(self, tensor):
        """(*, D) normalised → raw values."""
        mean = torch.from_numpy(self.mean).to(tensor.device)
        std  = torch.from_numpy(self.std ).to(tensor.device)
        return tensor * std + mean


# ──────────────────────────────────────────────────────────────
# Collate
# ──────────────────────────────────────────────────────────────
def collate_fn(batch):
    motions = torch.stack([b["motion"] for b in batch])   # (B, W, D)
    lengths = torch.tensor([b["length"] for b in batch])
    texts   = [b["text"] for b in batch]
    names   = [b["name"] for b in batch]
    B, W, _ = motions.shape
    mask    = torch.arange(W).unsqueeze(0) >= lengths.unsqueeze(1)
    return {
        "motion" : motions,
        "lengths": lengths,
        "mask"   : mask,
        "texts"  : texts,
        "names"  : names,
    }


# ──────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────
def build_dataloader(
    data_root,
    split       = "train",
    window_size = 60,
    stride      = 20,
    batch_size  = 32,
    num_workers = 4,
    input_type  = "feat263",
    **kwargs,
):
    dataset = HumanML3DDataset(
        data_root   = data_root,
        split       = split,
        window_size = window_size,
        stride      = stride,
        input_type  = input_type,
        **kwargs,
    )
    return DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = (split == "train"),
        num_workers = num_workers,
        collate_fn  = collate_fn,
        pin_memory  = True,
        drop_last   = (split == "train"),
    )


# ──────────────────────────────────────────────────────────────
# Sanity check
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    DATA_ROOT  = sys.argv[1] if len(sys.argv) > 1 else "./HumanML3D"
    INPUT_TYPE = sys.argv[2] if len(sys.argv) > 2 else "feat263"

    loader = build_dataloader(
        data_root   = DATA_ROOT,
        split       = "train",
        window_size = 60,
        stride      = 20,
        batch_size  = 8,
        num_workers = 0,
        input_type  = INPUT_TYPE,
    )
    batch = next(iter(loader))
    print("─" * 40)
    print(f"input_type : {INPUT_TYPE}")
    print(f"motion     : {batch['motion'].shape}")
    print(f"motion range: [{batch['motion'].min():.3f}, {batch['motion'].max():.3f}]")
    print(f"texts      : {batch['texts'][:2]}")
    print("─" * 40)