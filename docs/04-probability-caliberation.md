# Module 04 — Probability Calibration

A model can choose the right option yet assign it an unreliable probability. This module separates **predictive correctness** from **probability calibration**, then shows how to diagnose and adjust confidence without retraining the underlying model.

## Learning objectives

By the end of this module, you will be able to:

- define top-label calibration;
- construct and interpret a reliability diagram;
- compute Expected Calibration Error (ECE) and explain its limitations;
- fit a positive temperature on held-out logits; and
- design an evaluation split that avoids calibration leakage.

## 1. What calibration means

Suppose a product-relevance model makes many predictions with top-option probability near 0.80. If it is top-label calibrated, about 80% of those top predictions should be correct.

Calibration is a statement about **groups of predictions**, not a guarantee about one case. An individual output of 0.80 is still uncertain.

| Mean model confidence | Predictions | Correct | Empirical accuracy |
| ---: | ---: | ---: | ---: |
| 0.60 | 200 | 120 | 0.60 |
| 0.70 | 200 | 140 | 0.70 |
| 0.80 | 200 | 160 | 0.80 |
| 0.90 | 200 | 180 | 0.90 |

This teaching example is exactly calibrated within its displayed groups. A finite real sample will fluctuate, even when the underlying probabilities are calibrated.

Two terms are easy to confuse:

- **Model confidence** here means the probability assigned to the predicted option.
- **Empirical accuracy** is the observed fraction of correct predictions in a group.

Softmax ensures probabilities are non-negative and sum to one. It does not guarantee that confidence matches empirical accuracy.

## 2. Reliability diagrams

A reliability diagram groups predictions by confidence and compares each group's mean confidence with its observed accuracy.

![Reliability diagram with calibrated, overconfident, and underconfident points.](assets/module-04/reliability-diagram.svg)

*Figure 1. Points on the diagonal have matching confidence and accuracy. Points below it are overconfident; points above it are underconfident.*

> **Pause and predict:** a bin has mean confidence 0.85 and accuracy 0.70. Where does it appear relative to the diagonal?

For predictions indexed by $i$, define

$$
\hat y_i=\arg\max_k p_{ik},\qquad
c_i=\max_k p_{ik},\qquad
r_i=\mathbb 1(\hat y_i=y_i).
$$

For a non-empty confidence bin $B_m$:

$$
\operatorname{conf}(B_m)=\frac{1}{|B_m|}\sum_{i\in B_m}c_i,
$$

$$
\operatorname{acc}(B_m)=\frac{1}{|B_m|}\sum_{i\in B_m}r_i.
$$

A reliability diagram is an estimator: its appearance depends on sample size and bin construction. Sparse bins can be noisy, so always show bin counts alongside the curve.

## 3. Expected Calibration Error

The common binned top-label ECE summarizes the absolute gaps:

$$
\operatorname{ECE}
=\sum_{m=1}^{M}\frac{|B_m|}{N}
\left|\operatorname{acc}(B_m)-\operatorname{conf}(B_m)\right|.
$$

Consider 100 predictions:

| Bin | Samples | Mean confidence | Accuracy | Absolute gap | Weighted contribution |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 20 | 0.60 | 0.50 | 0.10 | 0.02 |
| 2 | 30 | 0.80 | 0.70 | 0.10 | 0.03 |
| 3 | 50 | 0.90 | 0.80 | 0.10 | 0.05 |

Therefore, $\operatorname{ECE}=0.10$, or 10 percentage points.

![Three confidence bins contribute weighted calibration gaps that sum to ECE.](assets/module-04/ece-aggregation.svg)

*Figure 2. ECE weights each bin's absolute confidence–accuracy gap by its share of examples. Large bins therefore contribute more than small bins with the same gap.*

> **Pause and predict:** if the first bin contained 40 rather than 20 examples while every gap stayed at 0.10, would ECE change?

### A careful NumPy implementation

~~~python
import numpy as np

def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)

def top_label_ece(logits, labels, n_bins=10):
    probabilities = softmax(np.asarray(logits, dtype=float))
    labels = np.asarray(labels)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # right=True puts an exact boundary in the lower-index bin.
    bin_ids = np.digitize(confidence, edges[1:-1], right=True)
    ece = 0.0
    rows = []

    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        count = int(mask.sum())
        mean_confidence = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        gap = abs(accuracy - mean_confidence)
        ece += (count / len(labels)) * gap
        rows.append((bin_id, count, mean_confidence, accuracy, gap))

    return ece, rows
~~~

This measures **top-label ECE**. Other definitions measure classwise or full-distribution calibration, so reports should name the variant.

### What ECE does not tell you

ECE is useful but incomplete:

- it changes with the number and placement of bins;
- finite samples make it noisy;
- cancellation within a bin can hide local miscalibration;
- it only evaluates the selected notion of calibration; and
- a low ECE does not imply high accuracy or good ranking.

Always report predictive metrics and a proper scoring rule such as log loss or Brier score alongside ECE. The 2019 paper [*Measuring Calibration in Deep Learning*](https://arxiv.org/abs/1904.01685) documents how common ECE design choices can change conclusions.

## 4. A calibrated model can still be weak

On a balanced binary dataset, a model that always emits $[0.5,0.5]$ has learned nothing about individual inputs. With deterministic tie-breaking, its top-label accuracy may be near 50%, matching its confidence and yielding a low ECE.

Calibration and discrimination answer different questions:

| Property | Question |
| --- | --- |
| Discrimination | Does the model separate better options from worse ones? |
| Calibration | Do reported probabilities match observed frequencies? |
| Decision value | Do resulting actions achieve acceptable cost or utility? |

A useful model needs all relevant properties. Calibration cannot substitute for predictive skill.

## 5. Temperature scaling

Temperature scaling adjusts logits after training:

$$
\mathbf p_T=\operatorname{softmax}(\mathbf z/T),\qquad T>0.
$$

- $T=1$ preserves the original distribution.
- $T>1$ softens it.
- $0<T<1$ sharpens it.

Because division by a positive scalar preserves logit order, temperature scaling preserves the predicted class and therefore preserves top-1 accuracy, apart from implementation-level tie behavior.

For logits $[6,2,0]$:

| Temperature | Option A | Option B | Option C |
| ---: | ---: | ---: | ---: |
| 0.5 | 99.97% | 0.03% | $<0.01$% |
| 1 | 97.96% | 1.79% | 0.24% |
| 2 | 84.38% | 11.42% | 4.20% |
| 5 | 57.12% | 25.67% | 17.20% |

![A fixed model feeds frozen logits through one learned positive temperature.](assets/module-04/temperature-scaling.svg)

*Figure 3. Temperature scaling learns one scalar on a held-out calibration split. The model weights remain frozen.*

> **Pause and predict:** can one scalar correct one subgroup that is overconfident and another that is underconfident?

Usually not. A single global temperature is deliberately limited: it cannot express input- or subgroup-specific corrections.

## 6. Fitting the temperature

Fit $T$ by minimizing negative log-likelihood on a held-out calibration set:

$$
T^*=\arg\min_{T>0}
-\sum_{i=1}^{N}
\log\left[\operatorname{softmax}(\mathbf z_i/T)_{y_i}\right].
$$

Parameterizing $T=\exp(\theta)$ guarantees positivity. The fitted temperature must then be evaluated on a separate test set.

A small framework-free optimizer is enough because this is a one-dimensional problem:

~~~python
def negative_log_likelihood(logits, labels, temperature):
    probabilities = softmax(logits / temperature)
    chosen = probabilities[np.arange(len(labels)), labels]
    return -np.log(np.clip(chosen, 1e-15, 1.0)).mean()

def fit_temperature(logits, labels, lower=0.05, upper=10.0, steps=80):
    # Golden-section search in log-temperature space.
    a, b = np.log(lower), np.log(upper)
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - ratio * (b - a), a + ratio * (b - a)

    for _ in range(steps):
        loss_c = negative_log_likelihood(logits, labels, np.exp(c))
        loss_d = negative_log_likelihood(logits, labels, np.exp(d))
        if loss_c < loss_d:
            b, d = d, c
            c = b - ratio * (b - a)
        else:
            a, c = c, d
            d = a + ratio * (b - a)

    return float(np.exp((a + b) / 2.0))
~~~

The original temperature-scaling study found the method effective on the architectures and datasets it evaluated; that is evidence for those experiments, not a universal guarantee. See Guo et al., [*On Calibration of Modern Neural Networks*](https://proceedings.mlr.press/v70/guo17a.html).

## 7. Controlled experiment

A transparent simulation makes the mechanism visible:

1. Sample latent logits $\mathbf z_i$.
2. Sample labels from $\operatorname{softmax}(\mathbf z_i)$.
3. Multiply the logits by 3 to create an overconfident model.
4. Fit $T$ on a calibration split.
5. Compare untouched test-set metrics before and after scaling.

Because the distorted logits are $3\mathbf z_i$, the population-optimal correction is $T=3$. A finite fitted value should be near 3, not exactly 3.

Expected qualitative results:

- test accuracy stays unchanged;
- negative log-likelihood usually decreases;
- ECE often decreases in this controlled setting; and
- the learned temperature is near the known distortion.

These are properties to verify by running the companion notebook, not fabricated benchmark outputs.

## 8. Evaluation without leakage

Use splits for distinct purposes:

~~~text
training set    → fit model weights
validation set  → choose architecture and hyperparameters
calibration set → fit temperature and policy thresholds
test set        → report final metrics once
~~~

Reusing the test set to fit $T$, choose bins, or select thresholds makes the reported evaluation optimistic. Under distribution shift, a temperature learned on old data can also become stale; monitor calibration on representative recent data.

For dynamic-option decision models, audit calibration across option counts and important slices. Adding or removing options changes the softmax denominator, so a global temperature learned for one option-set distribution may not transfer cleanly to another.

## 9. From probabilities to actions

Calibration helps a policy interpret probability, but it does not choose the policy. Accept, review, reject, or abstain thresholds should be selected from held-out data using explicit costs and operational constraints.

When the closed answer set may omit the correct response, include an 'other', abstain, or escalation option. For high-impact actions, keep deterministic policy checks and human review outside the model.

## Practical checklist

- Name the calibration target: top-label, classwise, or full distribution.
- Report sample counts and binning choices with reliability diagrams.
- Pair ECE with accuracy and a proper scoring rule.
- Fit calibration parameters on a dedicated held-out split.
- Evaluate once on untouched test data.
- Slice results by consequential groups and option-set characteristics.
- Recheck calibration after distribution or model changes.

## Mental model

~~~text
frozen model → logits → divide by fitted T → probabilities
                                             ↓
                         reliability + ECE + log loss
                                             ↓
                              external decision policy
~~~

Calibration asks whether probability statements match observed frequencies. ECE is one bin-dependent diagnostic. Temperature scaling is a simple global correction—not proof that probabilities are universally reliable.

## Knowledge check

1. Why can a model have low ECE and poor accuracy?
2. What information should accompany a reliability curve?
3. Why does positive temperature scaling preserve the predicted class?
4. Why must temperature fitting and final evaluation use different data?
5. What behavior can a single global temperature not correct?

The companion notebook, [04-probability-caliberation.ipynb](../notebooks/04-probability-caliberation.ipynb), implements every calculation with NumPy and includes exercises.
