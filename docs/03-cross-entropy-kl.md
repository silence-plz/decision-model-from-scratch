# Module 03 — Cross-Entropy, KL Divergence, and Soft Labels

Predicting the winning option is not the same as learning a target distribution. This module develops the losses that connect target probabilities to model logits.

## Learning objectives

By the end, you will be able to:

- compute cross-entropy for hard and soft targets;
- derive the logit gradient $p-q$;
- relate cross-entropy to forward KL divergence;
- explain why KL direction matters; and
- implement a small distribution-matching experiment.

## 1. The learning target

Suppose a customer searches for “shoes for a party.” Historical outcomes produce a target distribution

$$q=[0.60,0.30,0.10],$$

for casual, formal, and sports shoes. A model predicts

$$p=[0.90,0.05,0.05].$$

The winner is correct, but the model places too little mass on formal shoes. A loss over the whole distribution detects this mismatch.

> These are educational probabilities, not outputs from a trained production model.

## 2. One cross-entropy formula

Cross-entropy works with either a one-hot target or a probability distribution:

$$
H(q,p)=-\sum_i q_i\log p_i.
$$

All entries must be non-negative and sum to one. We use natural logarithms, so losses are measured in nats.

| Option | Hard target | Soft target | Prediction |
| --- | ---: | ---: | ---: |
| Casual | 1.00 | 0.60 | 0.90 |
| Formal | 0.00 | 0.30 | 0.05 |
| Sports | 0.00 | 0.10 | 0.05 |

For the hard target, the loss is $-\log(0.9)=0.1054$. For the soft target:

$$
-0.6\log(0.9)-0.3\log(0.05)-0.1\log(0.05)=1.2616.
$$

The losses answer different questions. The hard label rewards selecting casual shoes. The soft label also asks the model to preserve uncertainty among the alternatives.

## 3. The gradient explains the behavior

Let $z$ be logits and $p=\operatorname{softmax}(z)$. For a normalized, fixed target $q$:

$$
\frac{\partial H(q,p)}{\partial z_i}=p_i-q_i.
$$

| Option | Hard-label gradient | Soft-label gradient | Soft-label update |
| --- | ---: | ---: | --- |
| Casual | -0.10 | +0.30 | decrease logit |
| Formal | +0.05 | -0.25 | increase logit |
| Sports | +0.05 | -0.05 | increase logit |

Gradient descent subtracts the gradient. Under the soft target, the winning logit moves down because 90% exceeds its 60% target. When $p=q$, every component is zero.

![Hard and soft targets produce different gradient directions for the same prediction.](assets/module-03/gradient-directions.svg)

*Figure 1. The same prediction receives different training signals because the targets encode different information.*

> **Pause and predict:** under the soft target, which logit receives the largest upward push?

## 4. KL divergence

Forward KL divergence from target $q$ to model $p$ is

$$
D_{\mathrm{KL}}(q\|p)=\sum_i q_i\log\frac{q_i}{p_i}.
$$

For the example:

| Option | $q_i$ | $p_i$ | Contribution |
| --- | ---: | ---: | ---: |
| Casual | 0.60 | 0.90 | -0.2433 |
| Formal | 0.30 | 0.05 | +0.5375 |
| Sports | 0.10 | 0.05 | +0.0693 |
| **Total** | | | **0.3635** |

Individual terms may be negative, but the total is non-negative and equals zero only when the distributions match (apart from zero-probability edge cases).

Support matters. If $q_i>0$ but $p_i=0$, forward KL is infinite. Softmax in exact arithmetic gives positive probabilities, although finite-precision computation still requires stable log-softmax operations.

## 5. Cross-entropy and forward KL differ by a constant

Target entropy is

$$H(q)=-\sum_i q_i\log q_i.$$

Expanding the KL definition gives

$$
H(q,p)=H(q)+D_{\mathrm{KL}}(q\|p).
$$

Here, $H(q)=0.8979$, KL is $0.3635$, and cross-entropy is $1.2614$ (small differences reflect rounding).

When $q$ is fixed, $H(q)$ is constant with respect to model parameters. Soft-label cross-entropy and forward KL therefore have the same model gradients, even though their displayed values differ.

## 6. KL direction matters

KL is asymmetric:

$$D_{\mathrm{KL}}(q\|p)\ne D_{\mathrm{KL}}(p\|q).$$

| Direction | Weighting distribution | Infinite when |
| --- | --- | --- |
| Forward $D_{\mathrm{KL}}(q\|p)$ | target $q$ | $q_i>0$ and $p_i=0$ |
| Reverse $D_{\mathrm{KL}}(p\|q)$ | model $p$ | $p_i>0$ and $q_i=0$ |

“Mode-covering” and “mode-seeking” are useful intuitions only when the approximating family is restricted, such as fitting one Gaussian to a multimodal target. With unrestricted categorical probabilities, both directions have the same optimum: $p=q$.

## 7. Knowledge distillation

In distillation, a teacher can supply a distribution $q$ and a student learns to match it. The full distribution may carry information that the teacher's top choice discards.

Teacher probabilities are still model outputs—not ground truth or guaranteed calibration. Validate the teacher, preserve an abstain or escalation path when the option list may be incomplete, and evaluate the student on held-out outcomes.

Temperature-based distillation often uses softened teacher and student distributions. If logits are divided by temperature $T$, gradient magnitudes change; implementations commonly multiply the distillation term by $T^2$ to compensate. The exact weighting remains a training choice.

## 8. Stable NumPy implementation

```python
import numpy as np

def log_softmax(logits):
    shifted = logits - np.max(logits)
    return shifted - np.log(np.exp(shifted).sum())

q = np.array([0.6, 0.3, 0.1])
z = np.array([2.890372, 0.0, 0.0])
log_p = log_softmax(z)
p = np.exp(log_p)

cross_entropy = -(q * log_p).sum()
target_entropy = -(q * np.log(q)).sum()
forward_kl = cross_entropy - target_entropy
gradient = p - q
```

Avoid computing `np.log(softmax(z))` as separate naive operations for extreme logits. A stable log-softmax avoids overflow and loss of precision.

## 9. Three training questions

| Objective | What it teaches | Main caution |
| --- | --- | --- |
| Hard-label CE | favor an observed label | discards target ambiguity |
| Soft-label CE | match a target distribution | target quality limits learning |
| Forward KL | match the same distribution | zero/support handling matters |

The loss does not decide the downstream action. Thresholds and escalation rules remain policy choices based on costs and held-out data.

## Mental model

```text
target q ───────────────┐
                       ├─ cross-entropy ─ backpropagate ─ update logits
logits ─ log-softmax ─ p┘

cross-entropy = fixed target entropy + reducible forward KL
gradient with respect to logits = p - q
```

## Knowledge check

1. Why can soft-label training decrease the winning logit?
2. Why do forward KL and soft-label cross-entropy have identical gradients for fixed $q$?
3. When is forward KL infinite?
4. Why are “mode-covering” and “mode-seeking” not universal properties?
5. What information can a teacher distribution provide beyond its top option?

Use the companion notebook, [`03-cross-entropy-kl.ipynb`](../notebooks/03-cross-entropy-kl.ipynb), to reproduce the arithmetic and train three logits toward a soft target.
