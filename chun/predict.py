"""Stable command and import: `python -m chun.predict`."""

from .inference.predictor import ChunPredictor, main

__all__ = ["ChunPredictor", "main"]


if __name__ == "__main__":
    main()
