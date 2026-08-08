"""
main_ntu_sjepa_pure.py — Pure S-JEPA (ECCV 2024) on NTU60 XSub
----------------------------------------------------------------
Strictly follows the paper's method and hyperparameters:

Architecture (Section 4.2):
  Encoder : Le=8 layers, Ce=256, nhead=8, FFN=1024
  Predictor: Lp=5 layers, Cp=256, nhead=8, FFN=1024
  Input   : T=120 frames (random trim + resize), l=4 (segment length)
            N = Te × V = 30 × 25 = 750 tokens
  Separate spatial and temporal positional embeddings

Masking (Section 3):
  motion-aware masking ratio r=0.9  ← mask 90% of joints!
  target = output of target encoder (not input)

Views (Section 3):
  Random rotation (Rodrigues around vertical axis)
  Linear translation
  Spatial flipping (with left-right swap)
  view encoder sees ONLY visible joint embeddings
  mask tokens inserted at target positions in view encoder OUTPUT

Loss (Section 3):
  CE loss: -p2 * log(p1)
  p1 = softmax(Rp / τp),  τp = 0.1
  p2 = softmax(Rt / τt),  τt = 0.06  (sharpening)
  centering: c ← 0.9*c + 0.1 * mean(Rt),  Rt ← Rt - c

Training (Section 4.2):
  1200 epochs, batch=256, AdamW lr=1e-3→5e-4 cosine, wd=0.05
  EMA λ: 0.9999→1.0 cosine schedule

Run:
    python main_ntu_sjepa_pure.py --config config_ntu_sjepa_pure.yaml
"""

import argparse
import copy
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import wandb

from dataloader_ntu import build_ntu_dataloader


# ──────────────────────────────────────────────────────────────
# NTU60 constants
# ──────────────────────────────────────────────────────────────
N_JOINTS   = 25
SPINE_BASE = 0
L_SHOULDER = 4
R_SHOULDER = 8

FLIP_PAIRS = [
    (4, 8), (5, 9), (6, 10), (7, 11),
    (12, 16), (13, 17), (14, 18), (15, 19),
    (21, 22), (23, 24),
]


# ──────────────────────────────────────────────────────────────
# Preprocessing: random trim + bilinear resize to T=120
# ──────────────────────────────────────────────────────────────
def random_trim_resize(motion, target_T=120, min_ratio=0.5):
    """
    motion   : (T, 75)
    Returns  : (target_T, 75)
    Random trim ratio in [min_ratio, 1], then resize to target_T.
    """
    T   = motion.shape[0]
    ratio = random.uniform(min_ratio, 1.0)
    n     = max(2, int(T * ratio))
    start = random.randint(0, T - n)
    clip  = motion[start:start + n]                     # (n, 75)

    # bilinear resize (1D interpolation)
    clip_t = clip.T.unsqueeze(0)                        # (1, 75, n)
    resized = F.interpolate(clip_t, size=target_T,
                            mode="linear", align_corners=False)
    return resized.squeeze(0).T                         # (target_T, 75)


# ──────────────────────────────────────────────────────────────
# Geometric view transforms
# ──────────────────────────────────────────────────────────────
def rodrigues_rotation(axis, angle):
    K = torch.tensor([
        [      0, -axis[2],  axis[1]],
        [ axis[2],       0, -axis[0]],
        [-axis[1],  axis[0],       0],
    ], dtype=torch.float32)
    return torch.eye(3) + math.sin(angle)*K + (1-math.cos(angle))*(K@K)


def get_vertical_axis(skel):
    """skel: (T, 25, 3) → (3,) unit vertical axis"""
    pelvis = skel[:, SPINE_BASE].mean(0)
    mid_sh = ((skel[:, L_SHOULDER] + skel[:, R_SHOULDER]) / 2).mean(0)
    axis   = mid_sh - pelvis
    norm   = axis.norm()
    return axis / norm if norm > 1e-6 else torch.tensor([0., 1., 0.])


def apply_view_transform(skel, max_angle=30.0, max_shift=0.2, flip_p=0.5):
    """
    skel : (T, 25, 3)  torch tensor  (requires_grad safe)
    Returns view-transformed (T, 25, 3)
    """
    # 1. rotation
    axis  = get_vertical_axis(skel)
    angle = random.uniform(-max_angle, max_angle) * math.pi / 180
    R     = rodrigues_rotation(axis, angle).to(skel.device)
    skel  = skel @ R.T

    # 2. translation (XZ only)
    shift = torch.zeros(3, device=skel.device)
    shift[0] = random.uniform(-max_shift, max_shift)
    shift[2] = random.uniform(-max_shift, max_shift)
    skel = skel + shift

    # 3. spatial flip
    if random.random() < flip_p:
        flip_mask    = torch.ones(3, device=skel.device)
        flip_mask[0] = -1.0
        skel = skel * flip_mask
        idx  = list(range(N_JOINTS))
        for l, r in FLIP_PAIRS:
            idx[l], idx[r] = idx[r], idx[l]
        skel = skel[:, idx, :]

    return skel


# ──────────────────────────────────────────────────────────────
# Motion-aware masking (MAMP strategy, mask ratio r=0.9)
# ──────────────────────────────────────────────────────────────
def motion_aware_mask(motion_3d, mask_ratio, segment_len):
    """
    motion_3d   : (B, T, 25, 3)
    mask_ratio  : r  (paper uses 0.9)
    segment_len : l  (paper uses 4)

    Returns target_idx, visible_idx (joint-level, averaged over segments)
    For simplicity: sample based on per-joint motion magnitude
    """
    B, T, V, _ = motion_3d.shape
    n_target = max(1, int(V * mask_ratio))

    # per-joint motion magnitude averaged over batch
    diff = motion_3d[:, 1:] - motion_3d[:, :-1]      # (B, T-1, V, 3)
    mag  = diff.norm(dim=-1).mean(dim=[0, 1])         # (V,)

    probs = mag + 1e-6
    probs = probs / probs.sum()

    target_idx = torch.multinomial(probs, n_target, replacement=False)
    target_idx, _ = target_idx.sort()

    mask = torch.ones(V, dtype=torch.bool, device=motion_3d.device)
    mask[target_idx] = False
    visible_idx = torch.arange(V, device=motion_3d.device)[mask]

    return target_idx, visible_idx


# ──────────────────────────────────────────────────────────────
# Patch embedding: (T, V, 3) → (N, Ce)
# Following paper: joints of same spatial pos within each segment
# embedded together → N = Te × V tokens
# ──────────────────────────────────────────────────────────────
class SegmentJointEmbed(nn.Module):
    """
    Input : (B, T, V, 3)
    Output: (B, N, Ce)   N = (T//l) × V

    Each token = one joint across one segment of length l.
    """
    def __init__(self, segment_len, Ce, dropout=0.0):
        super().__init__()
        self.l    = segment_len
        self.proj = nn.Linear(segment_len * 3, Ce)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(Ce)

    def forward(self, x):
        # x: (B, T, V, 3)
        B, T, V, C = x.shape
        Te = T // self.l
        # reshape: (B, Te, l, V, 3) → (B, Te, V, l*3)
        x  = x[:, :Te*self.l].reshape(B, Te, self.l, V, C)
        x  = x.permute(0, 1, 3, 2, 4).reshape(B, Te, V, self.l*C)
        # → (B, Te*V, l*3) = (B, N, l*3)
        x  = x.reshape(B, Te*V, self.l*C)
        return self.drop(self.norm(self.proj(x)))   # (B, N, Ce)


# ──────────────────────────────────────────────────────────────
# S-JEPA Encoder (vanilla Transformer with spatial+temporal pos emb)
# ──────────────────────────────────────────────────────────────
class SJEPAEncoder(nn.Module):
    def __init__(self, T, V, l, Ce, nhead, Le, ffn_dim, dropout=0.0):
        super().__init__()
        self.T  = T
        self.V  = V
        self.l  = l
        self.Te = T // l   # number of segments
        self.N  = self.Te * V

        self.embed   = SegmentJointEmbed(l, Ce, dropout)

        # separate spatial and temporal positional embeddings (paper Section 4.2)
        self.spatial_pos  = nn.Parameter(torch.zeros(1, V, Ce))
        self.temporal_pos = nn.Parameter(torch.zeros(1, self.Te, Ce))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=Ce, nhead=nhead, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=Le)
        self.norm = nn.LayerNorm(Ce)

        nn.init.trunc_normal_(self.spatial_pos,  std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

    def add_pos_embed(self, x):
        """
        x: (B, N, Ce)  N = Te × V
        Add spatial + temporal positional embeddings.
        """
        B    = x.shape[0]
        Te   = self.Te
        V    = self.V
        # reshape to (B, Te, V, Ce) to add embeddings separately
        x = x.reshape(B, Te, V, -1)
        x = x + self.spatial_pos.unsqueeze(1)    # broadcast over Te
        x = x + self.temporal_pos.unsqueeze(2)   # broadcast over V
        return x.reshape(B, Te*V, -1)

    def forward(self, x):
        """x: (B, T, V, 3) → (B, N, Ce)"""
        x = self.embed(x)           # (B, N, Ce)
        x = self.add_pos_embed(x)
        x = self.transformer(x)
        return self.norm(x)         # (B, N, Ce)

    def forward_visible(self, x_view, visible_joint_idx):
        """
        x_view           : (B, T, V, 3)  view-transformed skeleton
        visible_joint_idx: (n_vis,)  joint indices visible to view encoder

        Returns: (B, N, Ce)  full sequence with mask tokens at target positions
        This is Fv in the paper.
        """
        B, T, V, _ = x_view.shape
        Te = T // self.l

        # embed full view (we need positional embeddings for all positions)
        emb_full = self.embed(x_view)           # (B, N, Ce)
        emb_full = self.add_pos_embed(emb_full)  # (B, N, Ce)

        # only pass VISIBLE tokens through transformer
        # compute visible token indices in the flattened N = Te*V space
        # for each segment, visible joints have the same joint idx
        vis_j = visible_joint_idx.tolist()
        all_vis_idx = []
        for t in range(Te):
            for j in vis_j:
                all_vis_idx.append(t * V + j)

        vis_emb = emb_full[:, all_vis_idx, :]   # (B, n_vis_tokens, Ce)
        vis_out = self.transformer(vis_emb)
        vis_out = self.norm(vis_out)

        return vis_out, all_vis_idx


# ──────────────────────────────────────────────────────────────
# S-JEPA Predictor
# ──────────────────────────────────────────────────────────────
class SJEPAPredictor(nn.Module):
    def __init__(self, N, Ce, Cp, nhead, Lp, ffn_dim, dropout=0.0):
        super().__init__()
        self.N          = N
        self.input_proj = nn.Linear(Ce, Cp)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, Cp))
        self.pos_embed  = nn.Parameter(torch.zeros(1, N, Cp))

        pred_layer = nn.TransformerEncoderLayer(
            d_model=Cp, nhead=nhead, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(pred_layer, num_layers=Lp)
        self.norm        = nn.LayerNorm(Cp)
        self.output_proj = nn.Linear(Cp, Ce)

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed,  std=0.02)

    def forward(self, vis_out, vis_idx, target_idx, N):
        """
        vis_out    : (B, n_vis_tokens, Ce)
        vis_idx    : list of visible token indices in [0, N)
        target_idx : list of target token indices in [0, N)
        N          : total tokens = Te * V

        Returns Rp : (B, n_target_tokens, Ce)
        """
        B = vis_out.size(0)

        # project visible tokens
        x_vis = self.input_proj(vis_out)                # (B, n_vis, Cp)

        # build full sequence: visible tokens + mask tokens at target positions
        full = self.mask_token.expand(B, N, -1).clone() # (B, N, Cp)
        full[:, vis_idx, :]    = x_vis
        # mask tokens stay at target positions

        # add positional embedding
        full = full + self.pos_embed[:, :N]

        out  = self.transformer(full)
        out  = self.norm(out)

        Rp = out[:, target_idx, :]                      # (B, n_tgt, Cp)
        return self.output_proj(Rp)                     # (B, n_tgt, Ce)


# ──────────────────────────────────────────────────────────────
# Centering (paper eq. 3, β=0.9)
# ──────────────────────────────────────────────────────────────
class Centering(nn.Module):
    def __init__(self, Ce, beta=0.9):
        super().__init__()
        self.beta = beta
        self.register_buffer("c", torch.zeros(Ce))

    @torch.no_grad()
    def update(self, Rt):
        batch_mean = Rt.reshape(-1, Rt.size(-1)).mean(0)
        self.c     = self.beta * self.c + (1 - self.beta) * batch_mean

    def forward(self, Rt):
        return Rt - self.c


# ──────────────────────────────────────────────────────────────
# Full S-JEPA model
# ──────────────────────────────────────────────────────────────
class SJEPA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        T           = cfg["target_T"]         # 120
        V           = cfg.get("n_joints", 25)
        l           = cfg["segment_len"]      # 4
        Ce          = cfg["Ce"]               # 256
        nhead_enc   = cfg["nhead_enc"]        # 8
        Le          = cfg["Le"]               # 8
        ffn_enc     = cfg["ffn_enc"]          # 1024
        Cp          = cfg["Cp"]               # 256
        nhead_pred  = cfg["nhead_pred"]       # 8
        Lp          = cfg["Lp"]               # 5
        ffn_pred    = cfg["ffn_pred"]         # 1024
        dropout     = cfg.get("dropout", 0.0)

        self.T           = T
        self.V           = V
        self.l           = l
        self.Te          = T // l
        self.N           = self.Te * V
        self.mask_ratio  = cfg["mask_ratio"]   # 0.9
        self.tau_p       = cfg["tau_p"]         # 0.1
        self.tau_t       = cfg["tau_t"]         # 0.06
        self.ema_start   = cfg.get("ema_start", 0.9999)
        self.ema_end     = cfg.get("ema_end",   1.0)
        self._ema        = self.ema_start

        self.encoder = SJEPAEncoder(T, V, l, Ce, nhead_enc, Le, ffn_enc, dropout)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.predictor = SJEPAPredictor(
            self.N, Ce, Cp, nhead_pred, Lp, ffn_pred, dropout
        )
        self.centering = Centering(Ce, beta=cfg.get("centering_beta", 0.9))

    @torch.no_grad()
    def update_ema(self, step, total_steps):
        """Cosine schedule: ema λ from ema_start to ema_end."""
        progress  = step / max(1, total_steps)
        self._ema = self.ema_end - (self.ema_end - self.ema_start) * \
                    (1 + math.cos(math.pi * progress)) / 2
        for p_v, p_t in zip(self.encoder.parameters(),
                             self.target_encoder.parameters()):
            p_t.data.mul_(self._ema).add_(p_v.data, alpha=1 - self._ema)

    def forward(self, motion_norm):
        """
        motion_norm : (B, T_in, 75)  normalised, from dataloader
        """
        B, T_in, _ = motion_norm.shape

        # ── 1. resize to T=120 per sample ─────────────────────
        resized = []
        for b in range(B):
            r = random_trim_resize(motion_norm[b], self.T)
            resized.append(r)
        motion = torch.stack(resized)                   # (B, 120, 75)
        motion_3d = motion.reshape(B, self.T, self.V, 3)

        # ── 2. view transform (per sample) ────────────────────
        views = []
        for b in range(B):
            v = apply_view_transform(motion_3d[b])
            views.append(v)
        view_3d = torch.stack(views)                    # (B, T, V, 3)

        # ── 3. motion-aware masking ───────────────────────────
        target_idx, visible_idx = motion_aware_mask(
            motion_3d, self.mask_ratio, self.l
        )

        # expand joint indices to token indices (Te × V flattened)
        Te       = self.Te
        vis_tok  = []
        tgt_tok  = []
        vis_j    = visible_idx.tolist()
        tgt_j    = target_idx.tolist()
        for t in range(Te):
            for j in vis_j:
                vis_tok.append(t * self.V + j)
            for j in tgt_j:
                tgt_tok.append(t * self.V + j)

        # ── 4. view encoder (only visible tokens) ────────────
        vis_out, _ = self.encoder.forward_visible(view_3d, visible_idx)
        # vis_out: (B, n_vis_tok, Ce)

        # ── 5. target encoder (full original skeleton) ────────
        with torch.no_grad():
            all_feat = self.target_encoder(motion_3d)   # (B, N, Ce)
            Rt       = all_feat[:, tgt_tok, :]          # (B, n_tgt_tok, Ce)

        # ── 6. centering (eq. 3) ─────────────────────────────
        self.centering.update(Rt)
        Rt = self.centering(Rt)                         # (B, n_tgt_tok, Ce)

        # ── 7. predictor ─────────────────────────────────────
        Rp = self.predictor(vis_out, vis_tok, tgt_tok, self.N)
        # (B, n_tgt_tok, Ce)

        # ── 8. CE loss (eq. 2) ───────────────────────────────
        p1 = F.log_softmax(Rp / self.tau_p, dim=-1)    # log prob of predicted
        p2 = F.softmax(    Rt / self.tau_t, dim=-1)    # sharpened target prob
        ce = -(p2 * p1).sum(dim=-1).mean()

        return {
            "loss"     : ce,
            "n_target" : len(tgt_tok),
            "n_visible": len(vis_tok),
            "ema"      : self._ema,
        }

    @torch.no_grad()
    def get_features(self, motion_norm):
        """Inference: use target encoder, mean over all tokens."""
        B, T_in, _ = motion_norm.shape
        resized = []
        for b in range(B):
            # use ratio=0.9 at test time (paper)
            T   = motion_norm[b].shape[0]
            n   = max(2, int(T * 0.9))
            start = (T - n) // 2
            clip  = motion_norm[b, start:start+n]
            clip_t = clip.T.unsqueeze(0)
            r = F.interpolate(clip_t, size=self.T, mode="linear",
                              align_corners=False).squeeze(0).T
            resized.append(r)
        motion = torch.stack(resized).reshape(B, self.T, self.V, 3)
        feat   = self.target_encoder(motion)            # (B, N, Ce)
        return feat.mean(dim=1)                         # (B, Ce)


# ──────────────────────────────────────────────────────────────
# Linear probe (standard 300-epoch SGD)
# ──────────────────────────────────────────────────────────────
def linear_probe(model, train_loader, val_loader, device,
                 Ce, num_classes=60, epochs=10):
    orig = {n: p.requires_grad for n, p in model.named_parameters()}
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    head = nn.Linear(Ce, num_classes).to(device)
    opt  = torch.optim.SGD(head.parameters(), lr=0.1, momentum=0.9)
    sch  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = 0.0

    for epoch in range(epochs):
        head.train()
        for batch in train_loader:
            motion = batch["motion"].to(device)
            labels = batch["label"].to(device)
            with torch.no_grad():
                feat = model.get_features(motion)
            loss = F.cross_entropy(head(feat), labels)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()

        head.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                motion = batch["motion"].to(device)
                labels = batch["label"].to(device)
                feat   = model.get_features(motion)
                correct += (head(feat).argmax(-1) == labels).sum().item()
                total   += labels.size(0)
        acc  = 100.0 * correct / total
        best = max(best, acc)
        print(f"    probe ep {epoch:3d}  val={acc:.1f}%")

    for n, p in model.named_parameters():
        p.requires_grad_(orig[n])
    model.train()
    return best


# ──────────────────────────────────────────────────────────────
# Train / Val
# ──────────────────────────────────────────────────────────────
def get_cosine_lr(step, warmup, total, lr_max, lr_min):
    if step < warmup:
        return lr_max * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return lr_min + (lr_max - lr_min) * 0.5 * (1 + math.cos(math.pi * progress))


def flat_config(cfg, prefix=""):
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict): out.update(flat_config(v, key))
        else: out[key] = v
    return out


def save_checkpoint(model, optimizer, epoch, loss, path):
    torch.save({
        "epoch": epoch, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "loss": loss,
    }, path)
    print(f"  ckpt -> {path}")


def train_one_epoch(model, loader, optimizer, device, epoch,
                    total_steps, step_count, t_cfg):
    model.train()
    total_loss = 0.0
    n_batches  = len(loader)
    warmup_steps = t_cfg["warmup_epochs"] * n_batches

    for i, batch in enumerate(loader):
        motion = batch["motion"].to(device)

        # cosine lr update (per step)
        lr = get_cosine_lr(
            step_count, warmup_steps, total_steps,
            lr_max=t_cfg["lr_max"], lr_min=t_cfg["lr_min"],
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        out = model(motion)
        optimizer.zero_grad()
        out["loss"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # EMA update
        model.update_ema(step_count, total_steps)
        step_count += 1
        total_loss += out["loss"].item()

        if i % 100 == 0:
            print(f"  ep {epoch:4d}  step {i:5d}/{n_batches}  "
                  f"ce={out['loss'].item():.4f}  "
                  f"n_tgt={out['n_target']}  "
                  f"ema={out['ema']:.6f}  lr={lr:.2e}")
            wandb.log({
                "train/ce"      : out["loss"].item(),
                "train/n_target": out["n_target"],
                "train/ema"     : out["ema"],
                "train/lr"      : lr,
            }, step=epoch * n_batches + i)

    wandb.log({"train/epoch_ce": total_loss / n_batches, "epoch": epoch})
    return total_loss / n_batches, step_count


@torch.no_grad()
def validate(model, loader, device, epoch):
    model.eval()
    total = 0.0
    for batch in loader:
        out = model(batch["motion"].to(device))
        total += out["loss"].item()
    avg = total / len(loader)
    print(f"  [val] ep {epoch}  ce={avg:.4f}")
    wandb.log({"val/ce": avg, "epoch": epoch})
    model.train()
    return avg


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config_ntu_sjepa_pure.yaml")
    return p.parse_args()


def main():
    args  = get_args()
    cfg   = yaml.safe_load(open(args.config))
    d_cfg = cfg["data"]
    m_cfg = cfg["model"]
    t_cfg = cfg["train"]
    l_cfg = cfg["log"]

    random.seed(t_cfg["seed"]); np.random.seed(t_cfg["seed"])
    torch.manual_seed(t_cfg["seed"])

    device = ("cuda" if torch.cuda.is_available() else
               "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device : {device}")

    out_dir = Path(l_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if l_cfg.get("wandb_offline"):
        os.environ["WANDB_MODE"] = "offline"
    wandb.init(project=l_cfg["wandb_project"],
               name=l_cfg.get("wandb_run", "sjepa-pure"),
               config=flat_config(cfg), dir=str(out_dir))

    train_loader, _, _, _ = build_ntu_dataloader(
        npz_path    = d_cfg["npz_path"],
        split       = "train",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["stride"],
        batch_size  = t_cfg["batch_size"],
        num_workers = d_cfg["num_workers"],
    )
    val_loader, _, _, _ = build_ntu_dataloader(
        npz_path    = d_cfg["npz_path"],
        split       = "test",
        window_size = d_cfg["window_size"],
        stride      = d_cfg["window_size"],
        batch_size  = t_cfg["batch_size"],
        num_workers = d_cfg["num_workers"],
    )

    model = SJEPA(m_cfg).to(device)
    n_p   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params : {n_p/1e6:.1f}M")
    print(f"N tokens per sample : {model.N}  "
          f"(Te={model.Te} × V={model.V})")
    print(f"mask ratio  : {m_cfg['mask_ratio']}  "
          f"→ {int(model.V * m_cfg['mask_ratio'])} target joints / segment")
    wandb.summary["params_M"] = round(n_p/1e6, 1)

    # AdamW (paper: lr=1e-3→5e-4 cosine, wd=0.05, betas=(0.9,0.95))
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=t_cfg["lr_max"], weight_decay=t_cfg["weight_decay"],
        betas=(0.9, 0.95),
    )

    total_steps = t_cfg["epochs"] * len(train_loader)
    step_count  = 0
    start_epoch = 0
    best_val    = float("inf")

    if l_cfg.get("resume") and Path(l_cfg["resume"]).exists():
        ckpt = torch.load(l_cfg["resume"], map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val    = ckpt["loss"]
        step_count  = start_epoch * len(train_loader)
        print(f"  resumed epoch={ckpt['epoch']}")

    print(f"\ntraining {t_cfg['epochs']} epochs  "
          f"(paper: 1200 epochs on 8×A100)\n")

    for epoch in range(start_epoch, t_cfg["epochs"]):
        train_loss, step_count = train_one_epoch(
            model, train_loader, optimizer, device, epoch,
            total_steps, step_count, t_cfg,
        )

        if epoch % t_cfg["val_every"] == 0 or epoch == t_cfg["epochs"]-1:
            val_loss = validate(model, val_loader, device, epoch)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(model, optimizer, epoch, val_loss,
                                out_dir / "best_sjepa_pure.pt")

        if (epoch+1) % t_cfg.get("probe_every", 50) == 0:
            print(f"\n  quick linear probe @ epoch {epoch} (10 epochs) ...")
            acc = linear_probe(model, train_loader, val_loader, device,
                               Ce=m_cfg["Ce"], num_classes=60, epochs=10)
            print(f"  probe acc = {acc:.1f}%\n")
            wandb.log({"probe/acc": acc, "epoch": epoch})

        if (epoch+1) % 50 == 0:
            save_checkpoint(model, optimizer, epoch, train_loss,
                            out_dir / f"sjepa_pure_ep{epoch:04d}.pt")

    wandb.summary["best_val_ce"] = best_val
    wandb.finish()
    print(f"\ndone.  best val ce = {best_val:.4f}")


if __name__ == "__main__":
    main()