# Module 02 — Accuracy, Confidence, and Uncertainty

A model can choose the right option while expressing the wrong degree of certainty. The central idea of this module is: **correctness, model confidence, uncertainty, and calibration answer different questions**.

## Learning objectives

By the end of this module, you will be able to:

- distinguish accuracy from confidence and calibration;
- explain why hard-label cross-entropy can keep widening a logit gap;
- distinguish aleatoric and epistemic uncertainty;
- calculate entropy, maximum probability, and top-two margin;
- explain what soft labels encode; and
- design an abstention policy without mistaking uncertainty scores for guarantees.

## 1. One decision, four questions

Suppose two product-relevance models each classify 85 of the same 100 held-out examples correctly. Both have 85% accuracy. If Model A's mean winning probability is 99% and Model B's is 85%, their accuracy still tells us nothing about whether either model is calibrated.

| Concept | Question it answers | Unit of analysis |
| --- | --- | --- |
| Accuracy | How often was the selected option correct? | A labeled dataset |
| Confidence | How much probability did the model assign to its selected option? | Usually one prediction |
| Predictive uncertainty | How dispersed is the predicted distribution? | One prediction or a dataset |
| Calibration | Do stated probabilities match observed frequencies? | Groups of predictions |

Average confidence matching average accuracy is not enough. A model could be underconfident on easy cases and overconfident on hard ones, with the errors canceling in the average. Calibration must be checked across meaningful probability ranges and subgroups.

![Accuracy, confidence, uncertainty, and calibration shown as separate layers.](assets/module-02/four-questions.svg)

*Figure 1. Four related measurements, each with a different object of evaluation.*

> **Pause and predict:** a model says 0.90 on one example and is correct. Is that evidence that its 0.90 predictions are calibrated?

No. Calibration is an empirical, group-level property.

## 2. Why confidence can keep growing

For a labeled example whose correct option is (y), cross-entropy is

$$
mathcal L=-log p_y.
$$

| (p_y) | Cross-entropy |
| ---: | ---: |
| 0.50 | 0.6931 |
| 0.70 | 0.3567 |
| 0.90 | 0.1054 |
| 0.99 | 0.0101 |
| 0.999 | 0.0010 |

The loss still decreases after the argmax is correct. For softmax cross-entropy,

$$
\frac{\partial mathcal L}{\partial z_i}=p_i-y_i.
$$

With logits ([2,0]), probabilities are approximately ([0.8808,0.1192]). If the first option is labeled correct, the gradient is

$$
[-0.1192,;0.1192].
$$

Gradient descent raises the correct logit and lowers the other one. The update shrinks as (p_y) approaches 1, but it does not become exactly zero at any finite logit gap.

This mechanism alone does **not** show that cross-entropy is intrinsically miscalibrated. Cross-entropy is a strictly proper scoring rule: in expectation, its optimum is the data-generating conditional distribution. Overconfidence in trained networks can arise from finite or biased data, hard labels that hide ambiguity, overfitting, model misspecification, optimization, selection effects, and distribution shift.

## 3. Some outcomes are genuinely ambiguous

Consider the query “shoes for party.” If repeated, representative observations produce:

| Preference | Frequency |
| --- | ---: |
| Casual sneakers | 60% |
| Formal shoes | 30% |
| Sports shoes | 10% |

Given no additional context, ([0.6,0.3,0.1]) may be a reasonable conditional target. A one-hot label from a single customer records that customer's outcome; it does not prove that every similar customer has the same preference.

Soft targets can preserve measured ambiguity:

$$
mathcal L_{\text{soft}}=-\sum_i q_ilog p_i.
$$

When the target is (q=[0.8,0.2]), the expected loss is minimized at (p=q), not at ([1,0]). But a soft label is only as trustworthy as its source. It may represent repeated outcomes, annotator disagreement, a teacher distribution, or label smoothing—and those meanings should not be conflated.

## 4. Aleatoric and epistemic uncertainty

Two broad sources of uncertainty are useful to distinguish:

| Source | Meaning | Example | What may reduce it? |
| --- | --- | --- | --- |
| Aleatoric | Ambiguity or noise inherent in the observed information | “Apple” could mean a fruit or a company | More relevant context; not merely more of the same data |
| Epistemic | Uncertainty due to limited model knowledge | An unfamiliar product family | Representative data, better coverage, or an appropriate model |

The boundary is problem-dependent. Information absent from one system's input may be available to another, turning apparently irreducible uncertainty into reducible uncertainty.

A single softmax vector does not reliably identify which source is present. A model can be sharply confident on an out-of-distribution input. Estimating epistemic uncertainty often needs extra evidence, such as ensembles, posterior approximations, distance or density diagnostics, or explicit shift detection.

## 5. Three summaries of one distribution

Let (mathbf p) be a distribution over (K) options.

### Maximum probability

$$
C(\mathbf p)=\max_i p_i.
$$

This is often called the model's confidence in its selected option. It ignores how the remaining probability is distributed.

### Top-two margin

$$
M(\mathbf p)=p_{(1)}-p_{(2)},
$$

where (p_{(1)}) and (p_{(2)}) are the largest and second-largest probabilities. A small margin indicates a close competitor.

### Entropy

$$
H(\mathbf p)=-\sum_{i=1}^{K}p_ilog p_i.
$$

Using natural logarithms, entropy is measured in nats. It ranges from 0 for a point mass to (log K) for the uniform distribution. Because the maximum changes with (K), comparisons across different option counts can use normalized entropy:

$$
H_{\text{norm}}(\mathbf p)=\frac{H(\mathbf p)}{\log K}, \qquad K>1.
$$

| Distribution | Max probability | Top-two margin | Entropy (nats) |
| --- | ---: | ---: | ---: |
| ([0.98,0.01,0.01]) | 0.98 | 0.97 | 0.112 |
| ([0.60,0.30,0.10]) | 0.60 | 0.30 | 0.898 |
| ([1/3,1/3,1/3]) | 0.333 | 0 | 1.099 |

![Three probability distributions with their confidence, margin, and entropy.](assets/module-02/uncertainty-metrics.svg)

*Figure 2. Maximum probability sees only the winner; margin sees its nearest rival; entropy sees the full distribution.*

> **Pause and predict:** ([0.6,0.39,0.01]) and ([0.6,0.2,0.2]) have equal maximum probability. Which has the smaller top-two margin? Which has higher entropy?

The first has the smaller margin; the second has higher entropy. Neither statistic establishes whether the probabilities are calibrated.

## 6. Measure calibration on held-out data

A reliability diagram groups predictions by stated probability and compares each group's mean confidence with its observed accuracy. Perfect population calibration would place the groups on the diagonal, but finite samples introduce noise.

Expected calibration error (ECE) is a popular summary:

$$
\operatorname{ECE}=\sum_{b=1}^{B}\frac{|S_b|}{n}
\left|\operatorname{acc}(S_b)-\operatorname{conf}(S_b)\right|.
$$

ECE depends on bin boundaries and can hide offsetting subgroup errors. Report the binning scheme, sample counts, and reliability diagram rather than treating one ECE value as definitive. Proper scoring rules such as log loss and Brier score complement calibration plots because they evaluate probabilistic predictions without arbitrary decision thresholds.

Calibration should be measured on data representative of deployment. A model calibrated on one population or time period may not remain calibrated after shift.

## 7. Uncertainty can support abstention

Suppose an action costs little when correct but is costly when wrong. A policy might:

- act when evidence is strong;
- request more information when the input is ambiguous;
- escalate when the model lacks coverage; or
- choose an explicit `other` option when the answer set is incomplete.

This policy should be evaluated with selective-risk or coverage curves. As the model abstains on more cases, does error on the remaining cases actually fall? A confidence threshold such as 0.8 is not universal; choose thresholds from held-out data, task costs, class balance, and operational capacity.

For high-impact decisions, keep hard constraints and human review outside the model. Entropy is a diagnostic, not a safety guarantee.

## 8. NumPy reference implementation

```python
import numpy as np

def softmax(logits):
    logits = np.asarray(logits, dtype=float)
    shifted = logits - logits.max()
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()

def uncertainty_metrics(probabilities):
    p = np.asarray(probabilities, dtype=float)
    positive = p[p > 0]
    entropy = -(positive * np.log(positive)).sum()
    ordered = np.sort(p)[::-1]
    margin = ordered[0] - ordered[1] if len(ordered) > 1 else 1.0
    normalized_entropy = entropy / np.log(len(p)) if len(p) > 1 else 0.0
    return {
        "confidence": p.max(),
        "top_two_margin": margin,
        "entropy_nats": entropy,
        "normalized_entropy": normalized_entropy,
    }

p = softmax([3.0, 1.0, -1.0])
print(p)
print(uncertainty_metrics(p))
```

This code measures uncertainty in a supplied distribution. It does not infer whether uncertainty is aleatoric or epistemic, and it does not test calibration.

## Mental model

```text
labeled held-out outcomes ───────────────► accuracy and calibration
                                                ▲
input ─► model ─► probability distribution ─────┤
                         │                      │
                         ├─ max probability    │
                         ├─ top-two margin     │
                         └─ entropy            │
                                                ▼
                                  cost-aware external policy
```

One probability vector can describe the model's current belief. Only repeated outcomes can test whether those beliefs deserve trust. A separate policy decides when to act, ask, abstain, or escalate.

## Knowledge check

1. Why does matching mean confidence to accuracy not prove calibration?
2. Why can cross-entropy keep increasing a correct prediction's logit gap?
3. What is the maximum entropy of a four-option distribution in nats?
4. What information does top-two margin capture that maximum probability omits?
5. Why can high softmax confidence fail to reveal epistemic uncertainty?
6. What evidence would you use to choose an abstention threshold?

The companion notebook, [`02-accuracy-confidence-uncertainity.ipynb`](../notebooks/02-accuracy-confidence-uncertainity.ipynb), explores these distinctions with deterministic simulations.
