# Module 07 — Decision Theory, Expected Utility, and Abstention

A model estimates what may be true. A policy chooses what to do with that estimate. The best action depends on both probabilities and the consequences of possible outcomes.

## Learning objectives

- Minimize expected cost to choose an action.
- Derive a cost-sensitive binary threshold.
- Calculate when abstention or escalation is worthwhile.
- Explain risk–coverage trade-offs and the limits of confidence thresholds.

## 1. Prediction and action

Suppose a model estimates a 70% chance that a product violates a policy. We could block it, allow it, or ask for review. “Violation is most likely” does not by itself determine the best action; false blocks, missed violations, and review have different costs.

Let $Y$ be the unknown outcome and $a$ an action. Its expected cost is

$$EC(a\mid x)=\sum_y P(y\mid x)C(a,y).$$

Choose the action with minimum expected cost (equivalently, maximum expected utility when $U=-C$).

![Probabilities and an explicit cost table combine to select an action.](assets/module-07/expected-cost-pipeline.svg)

*Figure 1. Probability estimation, the cost table, and the action policy are distinct steps.*

> **Pause and predict:** if a violation has probability 70%, must “block” be the best action?

## 2. Work through a cost table

Use illustrative costs in arbitrary units. Assume review resolves the case correctly.

| Action | Violation | Legitimate |
| --- | ---: | ---: |
| Block | 0 | 100 |
| Allow | 20 | 0 |
| Review | 5 | 5 |

At $P(violation)=0.70$:

$$EC(Block)=0.70(0)+0.30(100)=30$$
$$EC(Allow)=0.70(20)+0.30(0)=14$$
$$EC(Review)=5$$

Review has the lowest expected cost. These numbers are teaching assumptions, not measured business costs.

## 3. Derive the binary threshold

Let $p=P(Y=+\mid x)$, false-positive cost $C_{FP}$, and false-negative cost $C_{FN}$. With only two actions:

$$EC(+)= (1-p)C_{FP},\qquad EC(-)=pC_{FN}.$$

Choose positive when $EC(+)<EC(-)$, which gives

$$p>\frac{C_{FP}}{C_{FP}+C_{FN}}.$$

For costs 100 and 20, the threshold is $100/120\approx0.833$. The familiar 0.5 threshold follows when the two mistake costs are equal and probabilities are appropriate to the target population.

| $C_{FP}$ | $C_{FN}$ | Positive threshold |
| ---: | ---: | ---: |
| 10 | 10 | 0.500 |
| 100 | 20 | 0.833 |
| 20 | 100 | 0.167 |

## 4. Add abstention or escalation

Assume acting has zero cost when correct and cost $C_E$ when wrong. Review costs $C_R$ and resolves the case. Acting on the most probable answer has expected cost

$$EC(Act)=(1-p_{max})C_E.$$

Act when this is no larger than review cost:

$$p_{max}\geq1-\frac{C_R}{C_E}.$$

For $C_E=1$ and $C_R=0.1$, the threshold is 0.9. This reject rule assumes reliable probabilities and error-free review. With imperfect review, add its possible outcomes and costs to the same expected-cost calculation.

## 5. Risk and coverage

When a system may abstain, report both how often it acts and how often accepted decisions are wrong:

$$Coverage=\frac{accepted}{all},\qquad Risk=\frac{wrong\ accepted}{accepted}.$$

![Illustrative risk coverage curve.](assets/module-07/risk-coverage.svg)

*Figure 2. Illustrative only, not measured data. Compare risk at the same coverage; actual curves must come from representative held-out examples.*

> **Pause and predict:** a system has 99% accuracy while answering only 1% of cases. Is that useful for your workload?

Raising a confidence threshold often reduces coverage and selective risk, but this is not guaranteed under poor calibration or distribution shift. Report the curve or coverage at the selected operating point.

## 6. Cascade costs

A small model can handle routine cases and route others to a larger model or reviewer. For $N$ cases, small-model cost $c_s$ per case, escalation fraction $r$, and large-model cost $c_l$:

$$C_{cascade}=N(c_s+r c_l).$$

This simple estimate omits infrastructure, latency, review costs, and error rates. Compare at equal quality or include error costs; inference cost alone is insufficient.

## 7. A learned correctness head

Maximum softmax probability is a simple routing baseline. A learned correctness head may use hidden representations and question context, but must be trained from out-of-fold or held-out predictions to avoid learning from memorized answers. Its calibration and risk–coverage behavior need separate evaluation. Deterministic eligibility rules and human oversight should remain outside the model for high-impact actions.

```python
import torch.nn as nn

class DecisionHeads(nn.Module):
    def __init__(self, hidden_dim, num_options):
        super().__init__()
        self.option_head = nn.Linear(hidden_dim, num_options)
        self.correctness_head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.GELU(), nn.Linear(128, 1)
        )

    def forward(self, hidden):
        return self.option_head(hidden), self.correctness_head(hidden).squeeze(-1)
```

## Mental model

```text
probabilities + outcome/action costs → expected cost per action → act, review, or abstain
```

Probabilities describe uncertainty. Costs express priorities. The policy combines them; changing costs may change actions without retraining the probability model.

## Knowledge check

1. Under what assumptions does the 0.5 threshold follow?
2. How should imperfect review enter the calculation?
3. Why report selective risk with coverage?
4. Which data should train a correctness head, and why?
5. Which safety rules should remain outside the model?
