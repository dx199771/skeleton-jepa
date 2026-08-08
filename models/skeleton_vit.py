"""
Skeleton ViT Encoder for HumanML3D
Input:  (B, T, 263)  — T frames, 263-dim per frame
Output: (B, T//patch_size, d_model) — latent sequence

HumanML3D 263-dim breakdown:
  [0]       root angular velocity (Y axis)
  [1:3]     root linear velocity (XZ plane)
  [3]       root height
  [4:70]    joint positions  (22 joints x 3)
  [70:136]  joint velocities (22 joints x 3)
  [136:259] joint rotations  (22 joints x 6D)
  [259:263] foot contact     (4 binary flags)
"""

import torch
import torch.nn as nn
from einops import rearrange


# ─────────────────────────────────────────
# 1. Patch Embedding
#    Slice the time axis into patches, same idea as ViT image patches.
#    patch_size=4 means every 4 frames become one token.
#    e.g. T=120 -> 30 tokens
# ─────────────────────────────────────────
class TemporalPatchEmbed(nn.Module):
    def __init__(self, input_dim=263, patch_size=4, d_model=512):
        super().__init__()
        self.patch_size = patch_size
        # flatten patch_size frames and project to d_model
        self.proj = nn.Linear(input_dim * patch_size, d_model)

    def forward(self, x):
        # x: (B, T, 263)
        B, T, D = x.shape
        assert T % self.patch_size == 0, \
            f"T={T} must be divisible by patch_size={self.patch_size}"

        # merge every patch_size frames into one token
        x = rearrange(x, 'b (n p) d -> b n (p d)', p=self.patch_size)
        x = self.proj(x)   # (B, T//patch_size, d_model)
        return x


# ─────────────────────────────────────────
# 2. Positional Encoding
#    Learned positional embeddings so the model knows
#    the temporal position of each token.
# ─────────────────────────────────────────
class LearnedPosEmbed(nn.Module):
    def __init__(self, max_tokens=256, d_model=512, dropout=0.3):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens, d_model))
        self.dropout   = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        # x: (B, N, d_model)
        x = x + self.pos_embed[:, :x.size(1)]
        return self.dropout(x)


# ─────────────────────────────────────────
# 3. Transformer Block
#    Pre-Norm layout (norm before attention/mlp) for stable training.
# ─────────────────────────────────────────
class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, nhead=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        dim_ff = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, padding_mask=None):
        # self-attention with residual
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed,
                                key_padding_mask=padding_mask)
        x = x + attn_out

        # feed-forward with residual
        x = x + self.mlp(self.norm2(x))
        return x


# ─────────────────────────────────────────
# 4. Skeleton ViT Encoder (main)
# ─────────────────────────────────────────
class SkeletonViT(nn.Module):
    """
    ViT-style encoder for HumanML3D skeleton sequences.

    Args:
        input_dim  : input feature dim, fixed 263 for HumanML3D
        patch_size : frames per token (default 4)
        d_model    : latent dimension (default 512)
        nhead      : number of attention heads (default 8)
        num_layers : number of transformer blocks (default 6)
        mlp_ratio  : hidden dim multiplier inside MLP (default 4.0)
        dropout    : dropout rate (default 0.1)
        max_tokens : maximum number of tokens, i.e. max(T // patch_size)

    Input  : (B, T, 263)   — normalized HumanML3D features
    Output : (B, N, d_model)  where N = T // patch_size
    """
    def __init__(
        self,
        input_dim  = 263,
        patch_size = 4,
        d_model    = 512,
        nhead      = 8,
        num_layers = 6,
        mlp_ratio  = 4.0,
        dropout    = 0.1,
        max_tokens = 256,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.d_model    = d_model

        self.patch_embed = TemporalPatchEmbed(input_dim, patch_size, d_model)
        self.pos_embed   = LearnedPosEmbed(max_tokens, d_model, dropout)
        self.blocks      = nn.ModuleList([
            TransformerBlock(d_model, nhead, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, padding_mask=None):
        """
        x            : (B, T, 263)  normalized skeleton features
        padding_mask : (B, N) bool, True = padding token (optional)

        returns      : (B, N, d_model)
        """
        x = self.patch_embed(x)       # (B, N, d_model)
        x = self.pos_embed(x)         # add positional encoding

        for block in self.blocks:
            x = block(x, padding_mask)

        return self.norm(x)           # (B, N, d_model)

    def num_tokens(self, T):
        """Return number of tokens for a sequence of length T."""
        return T // self.patch_size


# ─────────────────────────────────────────
# 5. Helper: unpack 263-dim into named parts
# ─────────────────────────────────────────
def unpack_humanml3d(x):
    """
    Split (B, T, 263) into its semantic components.
    Useful for debugging or selective supervision.
    """
    return {
        "root_ang_vel": x[..., 0:1],     # (B, T, 1)
        "root_lin_vel": x[..., 1:3],     # (B, T, 2)
        "root_height":  x[..., 3:4],     # (B, T, 1)
        "joint_pos":    x[..., 4:70],    # (B, T, 66)  22 joints x 3
        "joint_vel":    x[..., 70:136],  # (B, T, 66)  22 joints x 3
        "joint_rot":    x[..., 136:259], # (B, T, 123) 22 joints x 6D
        "foot_contact": x[..., 259:263], # (B, T, 4)
    }


# ─────────────────────────────────────────
# 6. Quick sanity check
# ─────────────────────────────────────────
if __name__ == "__main__":
    B, T = 4, 120   # batch=4, 120 frames (6s at 20fps)
    x = torch.randn(B, T, 263)

    encoder = SkeletonViT(
        input_dim  = 263,
        patch_size = 4,    # 120 frames -> 30 tokens
        d_model    = 512,
        nhead      = 8,
        num_layers = 6,
    )

    latent = encoder(x)
    print(f"input  : {x.shape}")        # (4, 120, 263)
    print(f"output : {latent.shape}")   # (4, 30, 512)
    print(f"tokens : {encoder.num_tokens(T)}")  # 30

    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"params : {n_params / 1e6:.1f}M")   # ~20M

    # unpack check
    parts = unpack_humanml3d(x)
    for k, v in parts.items():
        print(f"  {k:15s}: {tuple(v.shape)}")