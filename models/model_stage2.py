"""
model_stage2.py — Biom-Conditioned Skeleton Predictor (Stage 2)
----------------------------------------------------------------
frozen SkeletonViT encoder  → latent from history skeleton
BiomConditionedPredictor    → latent + biom condition → future skeleton (F, 263)
"""

import torch
import torch.nn as nn

from models.skeleton_vit import SkeletonViT, TransformerBlock
from dataloader_stage2 import N_COND


# ──────────────────────────────────────────────────────────────
# Condition encoder: (B, C) → (B, 1, d_model)
# ──────────────────────────────────────────────────────────────
class CondEncoder(nn.Module):
    def __init__(self, n_cond, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_cond, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, cond):
        # cond: (B, C)
        return self.net(cond).unsqueeze(1)   # (B, 1, d_model)


# ──────────────────────────────────────────────────────────────
# Skeleton decoder: latent + cond → future skeleton (F, 263)
# ──────────────────────────────────────────────────────────────
class SkeletonDecoder(nn.Module):
    """
    Uses learnable future-query tokens (one per future frame).
    Transformer attends context + cond token, outputs future frames.
    """
    def __init__(self, d_model, n_future, pred_dim=256, nhead=4, num_layers=4):
        super().__init__()
        self.n_future     = n_future
        self.input_proj   = nn.Linear(d_model, pred_dim)
        # one learnable query token per future frame
        self.future_query = nn.Parameter(torch.zeros(1, n_future, pred_dim))
        self.blocks       = nn.ModuleList([
            TransformerBlock(pred_dim, nhead, mlp_ratio=2.0)
            for _ in range(num_layers)
        ])
        self.norm         = nn.LayerNorm(pred_dim)
        # project back to 263-dim skeleton features
        self.out_proj     = nn.Linear(pred_dim, 263)
        nn.init.trunc_normal_(self.future_query, std=0.02)

    def forward(self, context, cond_token):
        """
        context   : (B, N, d_model)   encoder latent tokens
        cond_token: (B, 1, d_model)   biom condition embedding
        returns   : (B, F, 263)       predicted future skeleton
        """
        B = context.size(0)

        # project context + condition into predictor space
        src = self.input_proj(
            torch.cat([context, cond_token], dim=1)
        )                                                   # (B, N+1, pred_dim)

        # append future query tokens
        queries = self.future_query.expand(B, -1, -1)       # (B, F, pred_dim)
        x = torch.cat([src, queries], dim=1)                # (B, N+1+F, pred_dim)

        for block in self.blocks:
            x = block(x)

        x      = self.norm(x)
        future = x[:, -self.n_future:]                      # (B, F, pred_dim)
        return self.out_proj(future)                        # (B, F, 263)


# ──────────────────────────────────────────────────────────────
# Full Stage 2 model
# ──────────────────────────────────────────────────────────────
class BiomConditionedModel(nn.Module):
    """
    Input:
        history_motion : (B, H, 263)  normalised skeleton history
        biom_cond      : (B, C)       high-semantic biom condition

    Output:
        pred_motion : (B, F, 263)     predicted future skeleton (normalised)
    """

    def __init__(
        self,
        encoder_cfg : dict,
        n_future    : int = 30,
        n_cond      : int = N_COND,
        pred_dim    : int = 256,
        pred_nhead  : int = 4,
        pred_layers : int = 4,
    ):
        super().__init__()

        # frozen encoder from stage 1
        self.encoder = SkeletonViT(**encoder_cfg)
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        d_model = encoder_cfg["d_model"]

        self.cond_encoder = CondEncoder(n_cond, d_model)
        self.decoder      = SkeletonDecoder(
            d_model    = d_model,
            n_future   = n_future,
            pred_dim   = pred_dim,
            nhead      = pred_nhead,
            num_layers = pred_layers,
        )

    def load_encoder(self, ckpt_path, device="cpu"):
        """Load encoder weights from a stage-1 SkeletonJEPA checkpoint."""
        ckpt  = torch.load(ckpt_path, map_location=device)
        state = ckpt["model"]
        encoder_state = {
            k.replace("encoder.", ""): v
            for k, v in state.items()
            if k.startswith("encoder.")
            and not k.startswith("encoder.target")
        }
        missing, unexpected = self.encoder.load_state_dict(
            encoder_state, strict=False
        )
        print(f"  encoder loaded from {ckpt_path}")
        if missing:
            print(f"  missing    : {missing[:3]}")
        if unexpected:
            print(f"  unexpected : {unexpected[:3]}")

    def forward(self, history_motion, biom_cond):
        # frozen encoder
        with torch.no_grad():
            latent = self.encoder(history_motion)    # (B, N, d_model)

        cond_token = self.cond_encoder(biom_cond)    # (B, 1, d_model)
        pred       = self.decoder(latent, cond_token) # (B, F, 263)
        return pred

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]