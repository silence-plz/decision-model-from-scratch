# Module 06 — Ordinal Predictions and Ranked Probability Score

Some decisions have categories with a meaningful order. Predicting “highly relevant” instead of “perfect match” is a smaller mistake than predicting “irrelevant.” The central idea is that **an ordinal scoring rule should evaluate where probability mass lies, not only how much mass lands on the observed category**.

## Learning objectives

By the end of this module, you will be able to:

- distinguish nominal categories from ordinal categories;
- turn a categorical distribution into cumulative threshold probabilities;
- calculate the normalized ranked probability score (RPS);
- explain why cross-entropy and ordinary Brier loss ignore category distance;
- compare RPS with loss on an expected numeric score; and
- implement and diagnose RPS for a batch of predictions.

## 1. Nominal versus ordinal outcomes

For a nominal question such as “Which product category is this?”, labels such as `shirt`, `laptop`, and `shoe` have no universal left-to-right order.

For an ordinal question such as “How relevant is this product?”, the options do:

| Level | Meaning |
| ---: | --- |
| 1 | Irrelevant |
| 2 | Slightly relevant |
| 3 | Moderately relevant |
| 4 | Highly relevant |
| 5 | Perfect match |

If the observed level is 5, predicting 4 is closer in order than predicting 1. The spacing between adjacent labels need not represent equal real-world utility, however. Ordinal labels specify an order; they do not automatically define an interval scale.

Always include an `other`, abstain, or escalation path if the closed scale can fail to describe the case. An abstention action may sit outside the ordinal scale rather than becoming a sixth ordered level.

## 2. What ordinary categorical losses miss

Assume the observed relevance level is 5. Consider two distributions:

$$
\mathbf p_A=[0.025,0.025,0.05,0.80,0.10]
$$

$$
\mathbf p_B=[0.80,0.05,0.025,0.025,0.10].
$$

Both assign $0.10$ to the observed category. Their cross-entropy losses are identical:

$$
\mathcal L_{\mathrm{CE}}=-\log(0.10)\approx2.3026.
$$

Their multiclass Brier losses are also identical because one distribution merely rearranges the same incorrect probabilities:

$$
\mathcal L_{\mathrm{Brier}}=\sum_{i=1}^{K}(p_i-y_i)^2=1.45375.
$$

Yet model A concentrates most of its remaining mass at level 4, while model B concentrates it at level 1. Neither cross-entropy nor ordinary multiclass Brier loss uses the supplied ordering.

## 3. Replace categories with threshold questions

For ordered categories, define the predicted cumulative distribution:

$$
F_k=\sum_{i=1}^{k}p_i=P(Y\le k).
$$

For an observed category $y$, define the cumulative target:

$$
O_k=\mathbb 1(y\le k).
$$

With five levels and an observation of 4, the one-hot target is $[0,0,0,1,0]$, while the cumulative target is $[0,0,0,1,1]$.

![An ordinal distribution is converted into four cumulative threshold questions.](assets/module-06/cumulative-thresholds.svg)

*Figure 1. A five-category prediction contains four informative threshold questions. The fifth cumulative value is always 1.*

> **Pause and predict:** if probability moves from level 1 to level 4 while the observation is level 5, which threshold errors shrink?

The first three cumulative probabilities shrink, moving them closer to the target value 0. This is how cumulative comparisons encode ordinal distance.

## 4. Ranked probability score

The normalized RPS for $K$ ordered categories is

$$
\operatorname{RPS}(\mathbf p,y)
=\frac{1}{K-1}\sum_{k=1}^{K-1}(F_k-O_k)^2.
$$

The final cumulative value is omitted because both predicted and observed cumulative distributions equal 1 there. The factor $1/(K-1)$ places this version between 0 and 1. Some libraries and papers report the unnormalized sum, so state the convention when comparing values.

RPS can be viewed as the average Brier loss across the binary events $Y\le1,\ldots,Y\le K-1$. It is a strictly proper scoring rule for an ordered categorical distribution: in expectation, reporting the true distribution uniquely minimizes the score.

### Worked example

For the two distributions above, with observed level 5:

$$
\mathbf F_A=[0.025,0.05,0.10,0.90,1]
$$

$$
\mathbf F_B=[0.80,0.85,0.875,0.90,1].
$$

The observed cumulative target is $[0,0,0,0,1]$. Therefore:

$$
\operatorname{RPS}_A
=\frac{0.025^2+0.05^2+0.10^2+0.90^2}{4}
=0.20578125,
$$

$$
\operatorname{RPS}_B
=\frac{0.80^2+0.85^2+0.875^2+0.90^2}{4}
=0.73453125.
$$

![Cross-entropy and Brier tie for two reordered distributions while RPS separates them.](assets/module-06/loss-comparison.svg)

*Figure 2. Lower is better within each metric. Bar lengths must not be compared across metrics because the scales differ.*

> **Pause and predict:** what would happen if levels 1 and 5 were swapped in the declared ordering?

RPS would encode that new order. A technically valid calculation can still be semantically wrong if the option order is wrong.

## 5. Deterministic predictions reveal the distance penalty

If both the prediction and observation put all mass on single categories, normalized RPS reduces to

$$
\operatorname{RPS}=\frac{|\hat y-y|}{K-1}.
$$

For five levels with $y=5$:

| Predicted level | RPS |
| ---: | ---: |
| 5 | 0.00 |
| 4 | 0.25 |
| 3 | 0.50 |
| 2 | 0.75 |
| 1 | 1.00 |

This identity is a useful diagnostic, but RPS is more general: it evaluates an entire probability distribution rather than only a point prediction.

## 6. Why expected-value error is not enough

Suppose levels are encoded as $1,\ldots,5$. These two distributions both have expected level 3:

$$
\mathbf p_C=[0,0,1,0,0],
\qquad
\mathbf p_D=[0.5,0,0,0,0.5].
$$

If the observed level is 3, squared error on the expected value is zero for both. RPS is 0 for $\mathbf p_C$ and 0.25 for $\mathbf p_D$.

Reducing a distribution to its mean discards uncertainty and shape. It also assumes the numeric spacing between levels is meaningful. RPS requires only their order.

## 7. Implement RPS from scratch

The following NumPy function accepts a batch of valid probability distributions and zero-based labels:

```python
import numpy as np

def ranked_probability_score(probabilities, labels):
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)

    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("expected shape [batch, categories] with at least 2 categories")
    if labels.shape != (probabilities.shape[0],):
        raise ValueError("labels must have shape [batch]")
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("rows must be probability distributions")
    if np.any((labels < 0) | (labels >= probabilities.shape[1])):
        raise ValueError("label outside category range")

    targets = np.eye(probabilities.shape[1])[labels]
    pred_cdf = np.cumsum(probabilities, axis=1)[:, :-1]
    target_cdf = np.cumsum(targets, axis=1)[:, :-1]
    return np.mean((pred_cdf - target_cdf) ** 2, axis=1)
```

For logits, apply a numerically stable softmax first. With padded variable-length option sets, mask invalid categories **before** normalization and compute each example using its actual ordered category count.

| Quantity | Shape for batch 32, levels 5 |
| --- | --- |
| Probabilities | `[32, 5]` |
| Labels | `[32]` |
| One-hot targets | `[32, 5]` |
| Cumulative arrays without final column | `[32, 4]` |
| Per-example RPS | `[32]` |

## 8. Gradients connect neighboring positions

Before accounting for the probability-simplex constraint, the derivative with respect to a probability is

$$
\frac{\partial\operatorname{RPS}}{\partial p_j}
=\frac{2}{K-1}\sum_{k=j}^{K-1}(F_k-O_k).
$$

Changing $p_j$ affects every cumulative threshold from $j$ onward. When probabilities come from softmax logits, training also backpropagates through the softmax Jacobian. This is why an RPS logit gradient can favor moving mass toward a nearby incorrect category on the way to the observed category.

Do not assume that adding RPS to cross-entropy is always better. A combined objective

$$
\alpha\mathcal L_{\mathrm{CE}}+\beta\mathcal L_{\mathrm{RPS}}
$$

introduces policy choices through $\alpha$ and $\beta$. Compare candidate objectives on held-out discrimination, calibration, ordinal error, and downstream cost.

## 9. From probabilities to actions

An ordinal distribution supports several summaries:

- expected level, if the numeric level spacing is defensible;
- expected gain, if a downstream ranking policy defines gain values;
- probability above a threshold, such as $P(Y\ge4)$;
- dispersion or entropy for diagnostics; and
- abstention or human review when uncertainty or risk is high.

These summaries are not interchangeable. Ranking by expected gain is a policy choice and does not automatically maximize a list-level metric such as NDCG. Evaluate the complete policy on representative held-out data.

The model should not make high-impact policy decisions alone. Keep deterministic constraints, cost-sensitive thresholds, and human review outside the probability estimator.

## 10. Common failure modes

- **Wrong order:** the declared category order does not match the domain meaning.
- **False spacing assumption:** ordinal labels are treated as equally spaced quantities without justification.
- **Mixed conventions:** normalized and unnormalized RPS values are compared directly.
- **Missing option:** the correct response is absent and no abstain or `other` path exists.
- **Padding leakage:** padded categories enter softmax or the cumulative sum.
- **Metric substitution:** a good RPS is treated as proof of calibration, robustness, or safety.
- **Threshold by habit:** a downstream action threshold is set to 0.5 without cost analysis.

## Mental model

```text
ordered probability mass
        ↓ cumulative sum
K − 1 threshold probabilities: P(Y ≤ k)
        ↓ squared error against observed thresholds
average threshold error = normalized RPS
```

Cross-entropy asks how much probability reached the observed category. Ordinary Brier loss evaluates category probabilities without using their order. RPS evaluates cumulative thresholds, so probability mass farther from the observation crosses more incorrect boundaries.

## Knowledge check

1. Why are there only $K-1$ informative cumulative thresholds for $K$ categories?
2. Why can cross-entropy tie two predictions that RPS separates?
3. What information is lost when a distribution is reduced to its expected level?
4. When does normalized RPS equal scaled absolute category error?
5. Why should an abstention action usually remain outside the ordinal scale?

The companion notebook, [`06-ordinal-prediction.ipynb`](../notebooks/06-ordinal-prediction.ipynb), reproduces the calculations and tests edge cases.

## References

- Epstein, E. S. (1969), [A Scoring System for Probability Forecasts of Ranked Categories](https://doi.org/10.1175/1520-0450(1969)008%3C0985:ASSFPF%3E2.0.CO;2).
- Gneiting, T., and Raftery, A. E. (2007), [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437).
