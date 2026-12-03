"""Distribution quality and top-label calibration diagnostics."""

import math


def diagnostics(probabilities: list[list[float]], labels: list[int], bins: int = 10) -> dict:
    """Accuracy, NLL, summed multiclass Brier, and top-label ECE."""
    if not probabilities or len(probabilities) != len(labels) or bins < 1:
        raise ValueError("Invalid evaluation data")
    n = len(labels)
    correct = nll = brier = ece = 0.0
    bucket_count = [0] * bins
    bucket_confidence = [0.0] * bins
    bucket_correct = [0.0] * bins
    for row, label in zip(probabilities, labels):
        if not row or not 0 <= label < len(row) or any(p < 0 or not math.isfinite(p) for p in row):
            raise ValueError("Invalid probability row or label")
        if not math.isclose(sum(row), 1.0, abs_tol=1e-6):
            raise ValueError("Probabilities must sum to one")
        prediction = max(range(len(row)), key=row.__getitem__)
        hit = int(prediction == label)
        confidence = row[prediction]
        bucket = min(int(confidence * bins), bins - 1)
        bucket_count[bucket] += 1
        bucket_confidence[bucket] += confidence
        bucket_correct[bucket] += hit
        correct += hit
        nll -= math.log(max(row[label], 1e-300))
        brier += sum((p - int(index == label)) ** 2 for index, p in enumerate(row))
    for count, conf_sum, hit_sum in zip(bucket_count, bucket_confidence, bucket_correct):
        if count:
            ece += abs(conf_sum / count - hit_sum / count) * count / n
    return {"accuracy": correct / n, "nll": nll / n,
            "brier_sum": brier / n, "top_label_ece": ece}


def ranked_probability_score(probabilities: list[float], label: int) -> float:
    """Normalized RPS for one ordered categorical prediction."""
    if len(probabilities) < 2 or not 0 <= label < len(probabilities):
        raise ValueError("RPS needs at least two ordered options and a valid label")
    if any(p < 0 or not math.isfinite(p) for p in probabilities):
        raise ValueError("Invalid probability")
    if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-6):
        raise ValueError("Probabilities must sum to one")
    cumulative = 0.0
    squared = 0.0
    for index, probability in enumerate(probabilities[:-1]):
        cumulative += probability
        observed = float(label <= index)
        squared += (cumulative - observed) ** 2
    return squared / (len(probabilities) - 1)
