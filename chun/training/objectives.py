"""Hard/soft cross-entropy and normalized ranked probability score."""

import torch
import torch.nn.functional as F

from ..data import QUESTION_TYPES


def ranked_probability_score(probabilities, labels, option_mask):
    """Mean normalized RPS for ordered Score rows (K >= 2)."""
    counts = option_mask.sum(dim=-1)
    if bool((counts < 2).any()):
        raise ValueError("RPS requires at least two valid ordered options")
    if bool((labels < 0).any()) or bool((labels >= counts).any()):
        raise ValueError("RPS labels must name valid options")
    thresholds = torch.arange(probabilities.shape[-1], device=probabilities.device)[None, :]
    predicted_cdf = probabilities.cumsum(dim=-1)
    observed_cdf = (thresholds >= labels[:, None]).to(probabilities.dtype)
    valid_thresholds = thresholds < (counts[:, None] - 1)
    squared = (predicted_cdf - observed_cdf).square() * valid_thresholds
    return (squared.sum(dim=-1) / (counts - 1)).mean()


def decision_loss(logits, labels, option_mask, question_types, *, rps_weight: float = 1.0,
                  soft_targets=None):
    """Supervised CE; add RPS only for Score rows, as covered in module 11."""
    if rps_weight < 0:
        raise ValueError("rps_weight must be nonnegative")
    observed = labels != -100
    if not bool(observed.any()):
        raise ValueError("No labeled rows in batch")
    if bool((labels[observed] < 0).any()) or bool((labels[observed] >= option_mask.sum(-1)[observed]).any()):
        raise ValueError("A label points to a padded option")
    log_probs = F.log_softmax(logits[observed], dim=-1)
    if soft_targets is None:
        ce = F.nll_loss(log_probs, labels[observed])
    else:
        targets = soft_targets[observed]
        if bool((targets < 0).any()) or not torch.allclose(targets.sum(-1), torch.ones_like(targets.sum(-1)), atol=1e-5):
            raise ValueError("Soft targets must be distributions")
        if bool((targets[~option_mask[observed]] > 0).any()):
            raise ValueError("Soft targets cannot assign mass to padded options")
        ce = -(targets * log_probs.masked_fill(~option_mask[observed], 0)).sum(-1).mean()
    score_rows = observed & (question_types == QUESTION_TYPES["score"])
    if not bool(score_rows.any()) or rps_weight == 0:
        return ce
    rps = ranked_probability_score(logits[score_rows].softmax(-1), labels[score_rows], option_mask[score_rows])
    return ce + rps_weight * rps
