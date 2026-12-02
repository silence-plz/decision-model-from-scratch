"""ModernBERT, question conditioning, and option Transformer through Module 12."""

import torch
from torch import nn

from ..config import DEFAULT_ARCHITECTURE, DEFAULT_CHECKPOINT
from .decision_transformer import DecisionTransformer


class Chun(nn.Module):
    """Jointly encode candidates, condition markers by question type, score each."""

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, freeze_backbone: bool = True,
                 num_heads: int = DEFAULT_ARCHITECTURE.num_heads,
                 num_layers: int = DEFAULT_ARCHITECTURE.num_layers,
                 expansion: int = DEFAULT_ARCHITECTURE.expansion,
                 dropout: float = DEFAULT_ARCHITECTURE.dropout,
                 backbone: nn.Module | None = None):
        super().__init__()
        if backbone is None:
            from transformers import AutoModel
            backbone = AutoModel.from_pretrained(checkpoint)
        self.backbone = backbone
        dim = self.backbone.config.hidden_size
        self.question_type_embedding = nn.Embedding(3, dim)
        nn.init.normal_(self.question_type_embedding.weight, mean=0.0, std=0.02)
        self.decision_transformer = DecisionTransformer(dim, num_heads, num_layers, expansion, dropout)
        self.scorer = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, input_ids, attention_mask, option_positions, option_mask, question_types):
        if input_ids.ndim != 2 or option_positions.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Expected input_ids [B,L] and option_positions [B,K]")
        if option_positions.shape != option_mask.shape or option_mask.dtype != torch.bool:
            raise ValueError("Option positions and Boolean option mask must have the same shape")
        if question_types.shape != input_ids.shape[:1]:
            raise ValueError("Expected question_types [B]")
        if not bool(option_mask.any(dim=1).all()):
            raise ValueError("Every row needs at least one valid option")
        valid_positions = option_positions[option_mask]
        if bool((valid_positions < 0).any()) or bool((valid_positions >= input_ids.shape[1]).any()):
            raise ValueError("Option position outside sequence length")
        safe_positions = option_positions.clamp(min=0, max=input_ids.shape[1] - 1)
        if not bool(attention_mask.gather(1, safe_positions)[option_mask].all()):
            raise ValueError("A valid option points to a padded token")
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        dim = hidden.shape[-1]
        indices = option_positions.unsqueeze(-1).expand(-1, -1, dim)
        options = hidden.gather(1, indices)
        type_vectors = self.question_type_embedding(question_types)[:, None, :]
        conditioned = options + type_vectors
        conditioned = conditioned.masked_fill(~option_mask.unsqueeze(-1), 0.0)
        refined = self.decision_transformer(conditioned, option_mask)
        logits = self.scorer(refined).squeeze(-1)
        return logits.masked_fill(~option_mask, float("-inf"))

    @torch.no_grad()
    def probabilities(self, batch: dict, temperature: float = 1.0):
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        logits = self(
            batch["input_ids"], batch["attention_mask"], batch["option_positions"],
            batch["option_mask"], batch["question_types"]
        )
        return (logits / temperature).softmax(dim=-1)
