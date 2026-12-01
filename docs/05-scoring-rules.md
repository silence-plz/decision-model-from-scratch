# Module 05 — Proper Scoring Rules

A probability forecast should be judged as a distribution, not only by whether its largest entry names the observed outcome. **Proper scoring rules reward honest probability estimates in expectation.** This module compares three such rules and shows why sharing an optimum does not imply sharing training dynamics.

## Learning objectives

By the end of this module, you will be able to:

- distinguish a score from its corresponding loss;
- explain proper and strictly proper scoring rules;
- calculate log, Brier, and spherical scores;
- compare their ranges and gradients; and
- decide when direct differentiation is sufficient for training.

## 1. Scores evaluate distributions

Suppose the observed answer is **Yes**:

| Forecast | \(P(\text{Yes})\) | \(P(\text{No})\) | Top-1 correct? |
| --- | ---: | ---: | --- |
| A | 0.90 | 0.10 | Yes |
| B | 0.60 | 0.40 | Yes |

Accuracy treats these forecasts alike. A scoring rule evaluates the complete forecast \(\mathbf p\) after observing outcome \(y\):

$$
S(\mathbf p,y).
$$

This chapter uses **higher-is-better scores** and **lower-is-better losses**. Authors sometimes reverse the sign, so always check the convention.

## 2. What “proper” means

Let outcomes really follow distribution \(\mathbf q\). Before observing one, a forecaster reports \(\mathbf p\). A score is proper when truthful reporting maximizes expected score:

$$
\mathbb E_{Y\sim\mathbf q}[S(\mathbf q,Y)]
\ge
\mathbb E_{Y\sim\mathbf q}[S(\mathbf p,Y)]
\quad\text{for every }\mathbf p.
$$

It is **strictly proper** when equality holds only for \(\mathbf p=\mathbf q\). For a coin with \(P(\text{heads})=0.7\), a strictly proper rule makes 0.7 the unique best report over repeated tosses. One toss does not reveal the latent probability; propriety is an expectation over outcomes.

Propriety does not guarantee that a trained model is calibrated. Finite data, optimization, model misspecification, and distribution shift can prevent the model from reaching the population optimum.

## 3. Logarithmic score

For observed class \(y\):

$$
S_{\log}(\mathbf p,y)=\log p_y,
\qquad
L_{\log}(\mathbf p,y)=-\log p_y.
$$

For a hard categorical label, log loss is cross-entropy. It depends on the probability assigned to the observed class.

| \(p_y\) | Log score | Log loss |
| ---: | ---: | ---: |
| 0.99 | -0.010 | 0.010 |
| 0.90 | -0.105 | 0.105 |
| 0.10 | -2.303 | 2.303 |
| 0.01 | -4.605 | 4.605 |

As \(p_y\to0\), log loss diverges. Implementations should compute it from logits with a stable log-softmax rather than taking the logarithm of a rounded probability.

## 4. Brier score

For one-hot target \(\mathbf e_y\), the summed multiclass Brier loss is

$$
L_{\text{Brier}}(\mathbf p,y)
=\sum_i(p_i-e_{y,i})^2.
$$

With \(\mathbf p=[0.7,0.2,0.1]\) and \(y=A\):

$$
L_{\text{Brier}}=(0.7-1)^2+0.2^2+0.1^2=0.14.
$$

Some libraries average over classes instead of summing. That changes the scale, not the minimizing forecast; report the convention when comparing values.

| Forecast | Distribution | Log loss | Summed Brier loss |
| --- | --- | ---: | ---: |
| A | \([0.60,0.39,0.01]\) | 0.511 | 0.3122 |
| B | \([0.60,0.20,0.20]\) | 0.511 | 0.2400 |

Both assign 0.60 to the observed class, but Brier loss also distinguishes how the remaining probability is distributed.

## 5. Spherical score

$$
S_{\text{sph}}(\mathbf p,y)
=\frac{p_y}{\lVert\mathbf p\rVert_2}
=\frac{\mathbf p^\top\mathbf e_y}
{\lVert\mathbf p\rVert_2\lVert\mathbf e_y\rVert_2}.
$$

Because a one-hot vector has norm 1, this is cosine similarity between the probability vector and target. A convenient loss is \(L_{\text{sph}}=1-S_{\text{sph}}\).

For \([0.7,0.2,0.1]\) with A observed, \(S_{\text{sph}}=0.7/\sqrt{0.54}\approx0.9526\). For categorical distributions the score lies in \([0,1]\), so this loss is bounded.

![The three losses react differently as probability moves toward or away from the observed class.](assets/module-05/scoring-rule-profiles.svg)

*Figure 1. Binary losses when Yes is observed. Log loss grows without bound near zero; Brier and spherical losses are bounded.*

> **Pause and predict:** which loss gives the strongest correction after a confidently wrong softmax prediction?

## 6. Compare the rules

| Property | Log loss | Summed Brier loss | Spherical loss |
| --- | --- | --- | --- |
| Formula | \(-\log p_y\) | \(\sum_i(p_i-e_{y,i})^2\) | \(1-p_y/\lVert\mathbf p\rVert_2\) |
| Minimum | 0 | 0 | 0 |
| Maximum | Unbounded | 2 | 1 |
| Strictly proper | Yes | Yes | Yes |
| Differentiable through softmax | Yes | Yes | Yes |

“Bounded” is not automatically better. A larger raw loss is not automatically a stronger learning signal; scale, curvature, parameterization, and optimizer behavior matter.

## 7. Same optimum, different gradients

Let logits \(\mathbf z\) produce \(\mathbf p=\operatorname{softmax}(\mathbf z)\). For log loss,

$$
\frac{\partial L_{\log}}{\partial z_i}=p_i-e_{y,i}.
$$

For Brier and spherical loss, the gradient passes through the softmax Jacobian:

$$
\frac{\partial p_i}{\partial z_j}
=p_i(\mathbb 1[i=j]-p_j).
$$

When softmax is saturated, this Jacobian can make their logit gradients small. For \(\mathbf p=[0.01,0.99]\) with the first class observed:

| Loss | Approximate gradient on first logit |
| --- | ---: |
| Log | -0.9900 |
| Brier | -0.0392 |
| Spherical | -0.0101 |

All point toward the observed class, but magnitudes differ. This is an optimization result for this parameterization—not evidence that one rule is universally superior.

![Log loss and probability-space losses take different derivative paths back to logits.](assets/module-05/gradient-paths.svg)

*Figure 2. The softmax–log-loss combination simplifies to \(\mathbf p-\mathbf y\); Brier and spherical losses retain the softmax Jacobian.*

> **Pause and predict:** what happens to the lower path when one softmax probability is almost 1?

## 8. NumPy reference implementation

~~~python
import numpy as np

def losses(probabilities, observed_index):
    p = np.asarray(probabilities, dtype=float)
    if np.any(p < 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError("probabilities must be non-negative and sum to 1")

    target = np.zeros_like(p)
    target[observed_index] = 1.0
    log_loss = -np.log(p[observed_index])
    brier_loss = np.square(p - target).sum()
    spherical_loss = 1.0 - p[observed_index] / np.linalg.norm(p)
    return log_loss, brier_loss, spherical_loss
~~~

These functions operate on probabilities for clarity. A training implementation should compute log loss stably from logits. For batch size \(B\) and \(K\) options, logits and probabilities have shape \([B,K]\), labels have shape \([B]\), and per-example losses have shape \([B]\).

## 9. Do these rules require reinforcement learning?

No. Each rule above is differentiable through softmax, so ordinary backpropagation can optimize it directly. A weighted objective such as

$$
L=\alpha L_{\log}+\beta L_{\text{sph}}
$$

is also differentiable for fixed weights.

Reinforcement-learning machinery becomes relevant when the objective includes sampled actions, non-differentiable downstream outcomes, delayed credit, environment interaction, or other structure that prevents ordinary differentiation. Calling a differentiable score a “reward” does not itself require policy gradients.

If exploring an RL-style alternative, compare it with the direct differentiable baseline under matched data, compute, and evaluation. Treat any advantage as an empirical result.

## 10. Choosing and evaluating a rule

- Use log loss when tiny probability on the observed event should receive an increasingly severe penalty.
- Use Brier loss when squared probability error and a bounded loss fit the application.
- Use spherical loss when direction in probability space is the intended geometry.
- State normalization and reduction conventions.
- Evaluate discrimination and calibration separately; a low proper loss blends both.
- Compare on representative held-out data, including shifts and rare outcomes.
- Keep thresholds, deterministic safeguards, and human review outside the model for high-impact actions.

These choices do not remove the need for an other, abstain, or escalation option when the answer space can be incomplete.

## Mental model

~~~text
latent outcome distribution q
          ↓ generates observed y
reported distribution p + observed y
          ↓ proper scoring rule
one numerical score
          ↓ expectation over many outcomes
truthful p = q is optimal
~~~

Proper rules agree on honest reporting at the population optimum. They disagree about penalty shape and gradient geometry, producing different finite-sample training behavior.

## Knowledge check

1. Why can a rule be strictly proper when training observes one outcome at a time?
2. Why do forecasts with equal \(p_y\) have equal log loss but different Brier loss?
3. What convention must be stated when reporting a multiclass Brier value?
4. Why can Brier's logit gradient become small for a saturated softmax?
5. When would an RL-style optimizer be justified instead of direct backpropagation?

## Primary references

- G. W. Brier, “[Verification of Forecasts Expressed in Terms of Probability](https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2)” (1950).
- Tilmann Gneiting and Adrian E. Raftery, “[Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437)” (2007).

The companion notebook, [05-scoring-rules.ipynb](../notebooks/05-scoring-rules.ipynb), reproduces the calculations, expected-loss minima, and finite-difference gradients.
