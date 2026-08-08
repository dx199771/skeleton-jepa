"""
dataloader_ntu.py — NTU RGB+D 60 XSub DataLoader
--------------------------------------------------
Input file: NTU60_XSub.npz
  x_train : (40091, 300, 150)  float32  150 = 25 joints x 3 x 2 persons
  y_train : (40091, 60)        float64  one-hot labels
  x_test  : (16487, 300, 150)
  y_test  : (16487, 60)

Each sample returned:
  motion : (window_size, 75)   person 0 only, 25 joints x 3, normalised
  label  : int                 action class (0-59)
  name   : str                 "sample_{idx}"
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class NTU60Dataset(Dataset):
    """
    Sliding-window dataset over NTU60 XSub skeleton sequences.

    Args:
        npz_path    : path to NTU60_XSub.npz
        split       : "train" | "test"
        window_size : frames per sample (default 60)
        stride      : sliding window step (default 30)
        person_idx  : which person to use (0 or 1, default 0)
        min_length  : skip clips shorter than this
    """

    def __init__(
        self,
        npz_path,
        split       = "train",
        window_size = 60,
        stride      = 30,
        person_idx  = 0,
        min_length  = 40,
    ):
        super().__init__()
        self.window_size = window_size
        self.stride      = stride
        self.input_dim   = 75   # 25 joints x 3

        # load data
        data = np.load(npz_path, allow_pickle=True)
        if split == "train":
            x_raw = data["x_train"]   # (N, 300, 150)
            y_raw = data["y_train"]   # (N, 60) one-hot
        else:
            x_raw = data["x_test"]
            y_raw = data["y_test"]

        # convert one-hot to class index
        labels = y_raw.argmax(axis=-1).astype(np.int64)   # (N,)

        # extract person 0: dims [0:75] = 25 joints x 3
        # layout: [j0_x, j0_y, j0_z, j1_x, ... j24_z, | j0_x(p1) ...]
        p_start = person_idx * 75
        x_p     = x_raw[:, :, p_start:p_start + 75]       # (N, 300, 75)

        # compute clip lengths (frames with non-zero data)
        lengths = (x_p.sum(axis=-1) != 0).sum(axis=-1)    # (N,)
        lengths = np.clip(lengths, min_length, 300)

        # normalise per-dimension
        flat       = x_p.reshape(-1, 75)
        self.mean  = flat.mean(axis=0).astype(np.float32)  # (75,)
        self.std   = flat.std(axis=0).astype(np.float32)
        self.std   = np.where(self.std < 1e-6, 1.0, self.std)

        x_norm = (x_p - self.mean) / self.std              # (N, 300, 75)

        # build sliding-window index
        self.samples = []   # (clip_idx, start_frame)
        self.x       = x_norm.astype(np.float32)
        self.labels  = labels

        for i in range(len(x_norm)):
            T = int(lengths[i])
            if T < min_length:
                continue
            if T <= window_size:
                self.samples.append((i, 0, T))
            else:
                for start in range(0, T - window_size + 1, stride):
                    self.samples.append((i, start, window_size))

        print(f"[NTU60Dataset] split={split}  "
              f"clips={len(x_norm)}  windows={len(self.samples)}  "
              f"input_dim={self.input_dim}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        clip_idx, start, length = self.samples[idx]
        window = self.x[clip_idx, start:start + length]   # (length, 75)

        # pad if needed
        if length < self.window_size:
            pad    = np.zeros((self.window_size - length, 75), dtype=np.float32)
            window = np.concatenate([window, pad], axis=0)

        label = int(self.labels[clip_idx])
        return {
            "motion": torch.from_numpy(window),            # (W, 75)
            "label" : label,
            "name"  : f"sample_{clip_idx}",
            "texts" : f"ntu_action_{label}",               # compat with HumanML3D code
        }

    def denorm(self, tensor):
        mean = torch.from_numpy(self.mean).to(tensor.device)
        std  = torch.from_numpy(self.std ).to(tensor.device)
        return tensor * std + mean


def collate_fn(batch):
    motions = torch.stack([b["motion"] for b in batch])
    labels  = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    texts   = [b["texts"] for b in batch]
    names   = [b["name"]  for b in batch]
    return {
        "motion": motions,   # (B, W, 75)
        "label" : labels,    # (B,)
        "texts" : texts,
        "names" : names,
    }


def build_ntu_dataloader(
    npz_path,
    split       = "train",
    window_size = 60,
    stride      = 30,
    batch_size  = 32,
    num_workers = 4,
    **kwargs,
):
    dataset = NTU60Dataset(
        npz_path    = npz_path,
        split       = split,
        window_size = window_size,
        stride      = stride,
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
    ), dataset.mean, dataset.std, dataset.input_dim


if __name__ == "__main__":
    import sys
    npz = sys.argv[1] if len(sys.argv) > 1 else "/mnt/welles/scratch/xu/NTU60_XSub.npz"
    loader, mean, std, dim = build_ntu_dataloader(npz, split="train",
                                                   batch_size=4, num_workers=0)
    batch = next(iter(loader))
    print(f"motion : {batch['motion'].shape}")    # (4, 60, 75)
    print(f"label  : {batch['label']}")
    print(f"range  : [{batch['motion'].min():.2f}, {batch['motion'].max():.2f}]")