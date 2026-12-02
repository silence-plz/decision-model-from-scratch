"""CLI settings for the forward-pass smoke run."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from . import DEFAULT_CHECKPOINT


@dataclass(frozen=True)
class SmokeConfig:
    model_dir: Path | None
    checkpoint: str
    input_path: Path | None
    max_length: int
    device: str


def parse_smoke_args() -> SmokeConfig:
    parser = argparse.ArgumentParser(description="Trace the actual Chun forward pass")
    parser.add_argument("--model-dir", type=Path, help="Trained artifact from chun.train")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help="Pretrained backbone used when --model-dir is absent")
    parser.add_argument("--input", type=Path, help="JSON object or array; defaults to two examples")
    parser.add_argument("--max-length", type=int, default=256,
                        help="Input limit when --model-dir is absent")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length must be positive")
    return SmokeConfig(args.model_dir, args.checkpoint, args.input, args.max_length, args.device)
