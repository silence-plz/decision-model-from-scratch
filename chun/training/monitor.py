"""Isolated TensorBoard run lifecycle and scalar logging."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4


class RunMonitor:
    def __init__(self, config, *, device: str, split_sizes: dict,
                 trainable_parameters: int, writer_factory=None):
        if writer_factory is None:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as error:
                raise RuntimeError("TensorBoard is required; install chun/requirements.txt") from error
            writer_factory = SummaryWriter

        run_name = config.run_name or f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
        self.directory = config.log_dir / run_name
        self.directory.mkdir(parents=True, exist_ok=False)
        settings = asdict(config)
        settings.update({"device": device, "split_sizes": split_sizes,
                         "trainable_parameters": trainable_parameters})
        (self.directory / "config.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")
        self.writer = writer_factory(log_dir=str(self.directory), flush_secs=15)
        self.scalar("model/trainable_parameters", trainable_parameters, 0)
        for name, size in split_sizes.items():
            self.scalar(f"data/{name}_examples", size, 0)

    def scalar(self, name: str, value, step: int) -> None:
        self.writer.add_scalar(name, float(value), step)

    def metrics(self, prefix: str, report: dict, step: int) -> None:
        for name, value in report.items():
            self.scalar(f"{prefix}/{name}", value, step)

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()
