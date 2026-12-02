"""Cost-based answer or review decision outside the model."""

import math


def choose_action(probabilities: list[float], options: list[str], *,
                  error_cost: float, review_cost: float,
                  other_option: str | None = "Other") -> dict:
    """Act or review under zero-cost-correct and error-free-review assumptions."""
    if len(probabilities) != len(options) or not options:
        raise ValueError("Options and probabilities must align")
    if error_cost <= 0 or review_cost < 0:
        raise ValueError("Costs must satisfy error_cost > 0 and review_cost >= 0")
    if any(p < 0 or not math.isfinite(p) for p in probabilities) or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-6):
        raise ValueError("Probabilities must form a distribution")
    winner = max(range(len(options)), key=probabilities.__getitem__)
    expected_error_cost = (1 - probabilities[winner]) * error_cost
    if (other_option is not None and options[winner] == other_option) or expected_error_cost > review_cost:
        return {"action": "review", "option": None, "index": None,
                "expected_error_cost": expected_error_cost}
    return {"action": "answer", "option": options[winner], "index": winner,
            "expected_error_cost": expected_error_cost}
