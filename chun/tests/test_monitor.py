import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from chun.config.training import parse_training_args
from chun.training.monitor import RunMonitor


class FakeWriter:
    def __init__(self, **kwargs):
        self.events = []
        self.closed = False

    def add_scalar(self, name, value, step):
        self.events.append((name, value, step))

    def flush(self):
        pass

    def close(self):
        self.closed = True


class MonitorTests(unittest.TestCase):
    def test_unique_run_and_config_are_saved(self):
        with patch("sys.argv", ["train"]):
            defaults = parse_training_args()
        with tempfile.TemporaryDirectory() as directory:
            config = replace(defaults, log_dir=Path(directory), run_name="experiment")
            monitor = RunMonitor(config, device="cpu", split_sizes={"train": 12},
                                 trainable_parameters=42, writer_factory=FakeWriter)
            monitor.scalar("train/loss", 0.5, 1)
            settings = json.loads((monitor.directory / "config.json").read_text())
            self.assertEqual(settings["trainable_parameters"], 42)
            self.assertEqual(settings["split_sizes"], {"train": 12})
            self.assertIn(("train/loss", 0.5, 1), monitor.writer.events)
            with self.assertRaises(FileExistsError):
                RunMonitor(config, device="cpu", split_sizes={}, trainable_parameters=0,
                           writer_factory=FakeWriter)
            monitor.close()
            self.assertTrue(monitor.writer.closed)


if __name__ == "__main__":
    unittest.main()
