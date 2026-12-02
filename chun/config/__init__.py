"""Shared defaults for Chun construction and saved model metadata."""

from dataclasses import dataclass


DEFAULT_CHECKPOINT = "answerdotai/ModernBERT-base"
DEFAULT_TRAIN_MAX_LENGTH = 128


@dataclass(frozen=True)
class ArchitectureConfig:
    """Option-level network settings; the backbone supplies its own hidden width."""

    num_heads: int = 12
    num_layers: int = 2
    expansion: int = 4
    dropout: float = 0.1


DEFAULT_ARCHITECTURE = ArchitectureConfig()
