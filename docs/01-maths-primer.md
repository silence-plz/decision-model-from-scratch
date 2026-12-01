# Module 01 — Mathematics of Decision-Making

A decision model turns a state and an explicit question into scores for a set of possible answers. The central idea in this module is simple: **choosing the largest score and producing trustworthy probabilities are different achievements**.

## Learning objectives

By the end of this module, you will be able to:

- explain the roles of logits, softmax, and temperature;
- compute a probability distribution from option scores;
- use cross-entropy to measure a labeled prediction;
- distinguish discrimination, calibration, and decision policy; and
- explain how one shared scorer can support a variable number of options.

## 1. From a question to a distribution

Suppose the state says that a customer is searching for red Nike running shoes. We ask:

> Which product should we recommend?

The available options are:

- A: Red Nike running shoes
- B: Blue Nike running shoes
- C: Red formal shoes
- D: Other / escalate

The fourth option matters. A closed list can omit the right answer, so a real decision interface needs an abstain, `other`, or escalation path.

A decision model assigns a probability to each supplied option:

$$
P(y=i \mid s,q,O), \qquad i \in O
$$

Here, $s$ is the state, $q$ is the question, and $O$ is the option set. These probabilities describe the model's current distribution over the supplied choices. They do **not** prove that the model is correct or calibrated.

![A state, question, and option set pass through a model and shared scorer to produce logits and probabilities.](assets/module-01/decision-pipeline.svg)

*Figure 1. A decision pipeline. The model scores every supplied option, then normalizes the scores together. “Single pass” in this setting means no autoregressive answer decoding; it does not mean zero computation or one kernel launch.*

> **Pause and predict:** if every logit increases by 10, should the final probabilities change?

## 2. Logits are relative scores

Assume the model produces three logits:

$$
\mathbf{z}=[3,1,-1].
$$

A logit is an unconstrained real-valued score. It can be positive, negative, or larger than 1. Only differences between logits matter to softmax.

Softmax converts the vector into a probability distribution:

$$
p_i=\frac{\exp(z_i)}{\sum_j \exp(z_j)}.
$$

For numerical stability, implementations subtract the largest logit before exponentiating:

$$
p_i=\frac{\exp(z_i-m)}{\sum_j \exp(z_j-m)}, \qquad m=\max_j z_j.
$$

This gives the same result because adding or subtracting one constant from every logit cancels in the ratio.

| Option | Logit $z_i$ | $\exp(z_i-3)$ | Probability |
| --- | ---: | ---: | ---: |
| A | 3 | 1.0000 | 86.68% |
| B | 1 | 0.1353 | 11.73% |
| C | -1 | 0.0183 | 1.59% |

The entries are non-negative and sum to 1, so they form a distribution over these three options.

### Two invariances—and one non-invariance

Softmax has useful structure:

1. **Shift invariance:** $\operatorname{softmax}(\mathbf z+c)=\operatorname{softmax}(\mathbf z)$ for any scalar $c$.
2. **Order preservation:** if $z_a>z_b$, then $p_a>p_b$.
3. **Scale sensitivity:** multiplying all logits by a positive constant usually changes the probabilities.

That third fact is why the same predicted option can carry very different model probabilities.

| Logits | Winning option | Probability of A |
| --- | --- | ---: |
| $[0.3,0.1,-0.1]$ | A | 40.18% |
| $[3,1,-1]$ | A | 86.68% |
| $[15,5,-5]$ | A | 99.995% |

Accuracy treats all three rows alike if A is correct. A probabilistic metric does not.

## 3. Temperature controls sharpness

Temperature rescales logits before softmax:

$$
p_i(T)=\frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}, \qquad T>0.
$$

- $T<1$ sharpens the distribution.
- $T=1$ leaves it unchanged.
- $T>1$ softens the distribution.
- As $T\to\infty$, probabilities approach a uniform distribution.
- As $T\to0^+$, mass concentrates on the largest logit; exact ties share the mass.

For a fixed positive temperature, the winning option does not change. Temperature changes reported probability, not the underlying ordering.

![Probability bars for the same logits at three temperatures.](assets/module-01/temperature-effects.svg)

*Figure 2. Temperature changes sharpness while preserving the winner for logits $[3,1,-1]$.*

> **Pause and predict:** which setting is most confident? Does that alone tell you which setting is best?

No. Temperature scaling can be fitted on held-out data to improve calibration, but confidence should be judged across many predictions, not from one example.

## 4. Learning from a labeled decision

Suppose option A is the labeled answer. Its one-hot target is

$$
\mathbf y=[1,0,0].
$$

Cross-entropy measures how much probability the model assigned to the labeled option:

$$
\mathcal L_{\text{CE}}(\mathbf y,\mathbf p)
=-\sum_i y_i\log p_i
=-\log p_A.
$$

With $p_A=0.8668$, the loss is about $0.143$. If the model assigned the labeled option only $0.10$, the loss would be about $2.303$.

For one example, the gradient with respect to each logit has an especially useful form:

$$
\frac{\partial \mathcal L}{\partial z_i}=p_i-y_i.
$$

The labeled option gets a negative gradient when its probability is below 1, pushing its logit upward during gradient descent. Other options get positive gradients, pushing their logits downward.

Cross-entropy is a proper scoring rule: in expectation, honest probabilities minimize the loss when the data distribution and optimization assumptions hold. That does not guarantee a finite trained neural network will be calibrated on new data; distribution shift, limited data, model misspecification, and optimization all matter.

## 5. A shared scorer supports dynamic options

A fixed $K$-class classifier usually has one output coordinate for each class. A dynamic-option decision interface instead supplies option descriptions at inference time. One common design contextualizes each option with the state and question, then applies the same scorer to every option representation:

$$
z_i=\mathbf w^\top \mathbf h_i+b.
$$

The vector $\mathbf h_i$ is the contextual representation of option $i$. Because $\mathbf w$ and $b$ are shared, the scorer can be applied to 3 options or 100 options.

```python
import numpy as np

option_embeddings = np.array([
    [0.8, 0.5, 0.2, 0.9],
    [0.3, 0.4, 0.1, 0.2],
    [0.1, 0.2, 0.0, 0.1],
])

weights = np.array([0.7, -0.2, 0.4, 0.6])
bias = -0.1
logits = option_embeddings @ weights + bias
probabilities = np.exp(logits - logits.max())
probabilities /= probabilities.sum()
```

This is a transparent educational scorer, not a trained model. Dynamic options also require a compatible training interface: sharing a scoring function alone does not guarantee that unseen option descriptions will work well.

Adding or removing an option changes the softmax denominator, so existing option probabilities can change even when their logits do not. The probabilities are conditional on the whole supplied option set.

## 6. Probability is not empirical confidence

If a model emits $0.90$, that is a model probability. To call it calibrated, we need empirical evidence across comparable predictions. Roughly, among predictions assigned probability near $0.90$, the relevant event should occur about 90% of the time.

This is a group-level property, not a guarantee about one case. A single prediction cannot establish calibration.

Consider two hypothetical groups of 100 predictions, each reported near 90%:

| Group | Correct outcomes | Incorrect outcomes | Interpretation |
| --- | ---: | ---: | --- |
| A | 90 | 10 | Consistent with 90% calibration in this sample |
| B | 60 | 40 | Overconfident in this sample |

Small samples are noisy, and real evaluations use bins or calibration estimators with held-out data. The key lesson is that softmax produces normalized scores, not a calibration certificate.

## 7. Keep three problems separate

| Layer | Question | Example evaluation |
| --- | --- | --- |
| Discrimination | Does the model rank useful options above poor ones? | Accuracy, ranking metrics |
| Calibration | Do probabilities match observed frequencies? | Reliability diagram, Brier score, log loss |
| Decision policy | What action should follow from the prediction? | Expected cost or utility on held-out data |

For example, a product system might accept, review, or reject an item. The thresholds between these actions are policy choices. They should reflect error costs, class balance, operational capacity, and held-out results—not a habitual threshold of 0.5.

For high-impact actions, deterministic constraints and human review should remain outside the probabilistic model. A probability is evidence for a policy, not the policy itself.

## 8. Practical checklist

When you inspect a decision distribution, ask:

- What exact state, question, and option set is it conditional on?
- Is there an `other`, abstain, or escalation option?
- Are logits normalized stably?
- Was calibration measured on representative held-out data?
- Could the option set or data distribution have shifted?
- Were action thresholds chosen from explicit costs and evidence?

## Mental model

```text
context + explicit options
          ↓
contextual option representations
          ↓ shared scorer
relative logits
          ↓ softmax (possibly temperature-scaled)
model probabilities
          ↓ external policy + safeguards
action, abstention, or review
```

Logits decide the ranking. Softmax expresses that ranking as a distribution. Training adjusts the logits. Calibration tests whether probabilities deserve empirical trust. Policy decides what to do with them.

## Knowledge check

1. Why does adding 100 to every logit leave softmax unchanged?
2. Can multiplying every logit by 10 change the predicted option? Can it change its probability?
3. If a model outputs 0.98 once, what evidence is still needed before calling it calibrated?
4. Why can adding an option change the probabilities of all existing options?
5. Why should an action threshold be selected from costs and held-out data?

The companion notebook, [`01-maths-primer.ipynb`](../notebooks/01-maths-primer.ipynb), turns these questions into small, reproducible experiments.
