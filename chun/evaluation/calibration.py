"""Stable softmax and held-out temperature fitting."""

import math


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    if not logits or temperature <= 0 or any(not math.isfinite(x) for x in logits):
        raise ValueError("Need finite logits and a positive temperature")
    scaled = [x / temperature for x in logits]
    peak = max(scaled)
    weights = [math.exp(x - peak) for x in scaled]
    total = sum(weights)
    return [weight / total for weight in weights]


def fit_temperature(logits: list[list[float]], labels: list[int],
                    lower: float = 0.05, upper: float = 10.0, steps: int = 80) -> float:
    """Fit one positive temperature on calibration data, separate from test data."""
    if not logits or len(logits) != len(labels) or not 0 < lower < upper or steps < 1:
        raise ValueError("Invalid calibration data or search interval")
    for row, label in zip(logits, labels):
        if not 0 <= label < len(row):
            raise ValueError("Label must name a valid option")

    def loss(log_temperature):
        temperature = math.exp(log_temperature)
        return -sum(math.log(max(softmax(row, temperature)[label], 1e-300))
                    for row, label in zip(logits, labels)) / len(labels)

    a, b = math.log(lower), math.log(upper)
    ratio = (math.sqrt(5) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    for _ in range(steps):
        if loss(c) < loss(d):
            b, d = d, c
            c = b - ratio * (b - a)
        else:
            a, c = c, d
            d = a + ratio * (b - a)
    return math.exp((a + b) / 2)
