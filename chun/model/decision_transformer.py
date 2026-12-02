"""Non-causal, option-level Transformer from Module 12."""

import torch
from torch import nn
from torch.nn import functional as F


class OptionAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or option_mask.shape != x.shape[:2] or option_mask.dtype != torch.bool:
            raise ValueError("Expected options [B,K,D] and Boolean option_mask [B,K]")
        if not bool(option_mask.any(dim=-1).all()):
            raise ValueError("Every row needs at least one valid option")
        batch_size, option_count, hidden_dim = x.shape
        x = x.masked_fill(~option_mask.unsqueeze(-1), 0.0)
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def heads(tensor):
            return tensor.reshape(batch_size, option_count, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = heads(q), heads(k), heads(v)
        # In SDPA a True Boolean mask means the key is allowed.
        keys_allowed = option_mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=keys_allowed,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, option_count, hidden_dim)
        projected = self.out_proj(attended)
        return projected.masked_fill(~option_mask.unsqueeze(-1), 0.0)


class DecisionFFN(nn.Module):
    def __init__(self, hidden_dim: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        if expansion < 1:
            raise ValueError("expansion must be positive")
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * expansion, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DecisionTransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 12,
                 expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.attention = OptionAttention(hidden_dim, num_heads, dropout)
        self.ffn = DecisionFFN(hidden_dim, expansion, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
        invalid = ~option_mask.unsqueeze(-1)
        x = x.masked_fill(invalid, 0.0)
        x = x + self.dropout(self.attention(self.norm1(x), option_mask))
        x = x.masked_fill(invalid, 0.0)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x.masked_fill(invalid, 0.0)


class DecisionTransformer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 12, num_layers: int = 2,
                 expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        if num_layers < 0:
            raise ValueError("num_layers cannot be negative")
        self.layers = nn.ModuleList([
            DecisionTransformerBlock(hidden_dim, num_heads, expansion, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
        x = x.masked_fill(~option_mask.unsqueeze(-1), 0.0)
        for layer in self.layers:
            x = layer(x, option_mask)
        return x
