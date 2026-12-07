# Module 13 — Shared Option Scoring

An encoder and option attention stack produce one contextual vector per candidate answer. A **shared scoring head** maps each vector to one raw logit, regardless of how many candidates the question has. The task then determines how to turn those logits into probabilities and a training loss.

## Learning objectives

- Explain how a shared scorer differs from a fixed-class classifier.
- Trace `[B,K,D]` option vectors through a scorer to `[B,K]` logits.
- Choose softmax or sigmoid for the answer semantics, and mask padded options correctly.
- Derive the shared linear head's gradient and distinguish logit scale from calibration.

## 1. One function, many options

Let $h_i\in\mathbb{R}^D$ be the contextual vector for option $i$. A linear scorer uses the *same* $w\in\mathbb{R}^D$ and scalar $b$ for every option:

$$z_i=w^\top h_i+b.$$

For a batch with $B$ questions, at most $K$ options per question, and width $D$, the input is `[B,K,D]` and the logits are `[B,K]`. A fixed five-class classifier instead maps one input vector directly to five outputs using five learned class rows. The shared head's parameter count does not grow with $K$.

![One shared scoring head maps each contextual option vector to a scalar logit.](assets/module-13/shared-scorer.svg)

*Figure 1. Each option uses the same scorer parameters. Pause and predict: can a new option change an existing option's raw logit? Yes, if the upstream encoder or option attention changes its contextual vector; the scorer itself still has the same parameters.*

This architecture can accept an option label unseen during training without adding an output neuron. **It does not establish that the model understands the label.** That depends on the text representation, training data, and evaluation on held-out options. Include an `other`, abstain, or escalation path when the supplied choices might omit the answer.

The [Laya Studio option-marker description](https://laya.studio/learn/option-marker-scoring) documents a related design: contextual marker vectors pass through a shared LayerNorm → Linear → GELU → Linear scorer and receive one logit each. Its documented `choice`, `score`, and `noul` question types are Laya-specific interfaces, not universal decision-model primitives. The examples below are educational architecture choices, not measured Laya outputs.

## 2. A transparent scoring example

Suppose a shopper asks for **red Nike running shoes under ₹3,000**. Imagine that four dimensions of each option vector already represent these binary matches:

| Product | Brand | Colour | Category | Price |
| --- | ---: | ---: | ---: | ---: |
| A: red Nike running, ₹2,499 | 1 | 1 | 1 | 1 |
| B: blue Nike running, ₹2,499 | 1 | 0 | 1 | 1 |
| C: red Adidas running, ₹2,499 | 0 | 1 | 1 | 1 |
| D: red Nike casual, ₹3,999 | 1 | 1 | 0 | 0 |

With toy weights $w=[3,2,4,1]$ and $b=0$, the logits are `[10,8,7,5]`. Softmax gives approximately `[83.9%,11.4%,4.2%,0.6%]`. These are **hand-built feature scores**, not trained-model probabilities or evidence of calibration. Real hidden dimensions rarely map this neatly to named attributes. In the [notebook](../notebooks/13-share-option-scoring.ipynb), change a weight or temperature and recalculate the distribution.

## 3. Linear versus nonlinear heads

A linear scorer can combine features, but it cannot create an interaction from two raw binary features by itself. If the desired scores for `(brand, colour)` are `(0,0)→0`, `(1,0)→1`, `(0,1)→1`, and `(1,1)→5`, then a linear function that fits the first three must assign `2` to `(1,1)`. A multilayer perceptron (MLP) can learn the extra interaction.

The upstream encoder and option attention are already nonlinear, so a linear head may still be sufficient when they encode the interaction in $h_i$. Compare heads on held-out data rather than assuming that more head parameters help.

```python
import torch
from torch import nn

class OptionScoringHead(nn.Module):
    def __init__(self, hidden_dim: int = 768, intermediate_dim: int | None = None,
                 dropout: float = 0.1):
        super().__init__()
        width = hidden_dim if intermediate_dim is None else intermediate_dim
        self.scorer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )

    def forward(self, option_hidden: torch.Tensor) -> torch.Tensor:
        # [B,K,D] -> [B,K,1] -> [B,K]
        return self.scorer(option_hidden).squeeze(-1)

torch.manual_seed(42)
head = OptionScoringHead().eval()
assert head(torch.randn(16, 5, 768)).shape == (16, 5)
```

LayerNorm normalizes features within each option vector and learns a scale and shift. The first linear layer mixes dimensions, GELU adds nonlinearity, and the last linear layer produces a scalar. Dropout is an **optional educational addition**; it is disabled by `.eval()` in the shape check. No probability activation belongs inside this head.

At `hidden_dim = intermediate_dim = 768`, the parameter counts are:

| Layer | Parameters |
| --- | ---: |
| LayerNorm | 1,536 |
| Linear(768, 768) | 590,592 |
| GELU and dropout | 0 |
| Linear(768, 1) | 769 |
| **Total** | **592,897** |

The same head has 592,897 parameters for two or 100 options, although processing more options still costs computation and memory. A plain `Linear(768,1)` has 769 parameters; `LayerNorm(768)` followed by it has 2,305.

## 4. What do the logits mean?

The answer schema determines the probability rule. For one mutually exclusive answer, softmax competes across the **valid options of one question**. For independently true labels, sigmoid acts on each valid logit separately:

$$p_i^{\mathrm{choice}}=\frac{e^{z_i}}{\sum_{j\in V}e^{z_j}},\qquad p_i^{\mathrm{multi}}=\frac{1}{1+e^{-z_i}}.$$

Here $V$ is the set of valid option positions. With toy logits `[3,2,-1]`, softmax gives about `[72.1%,26.5%,1.3%]`; sigmoid gives about `[95.3%,88.1%,26.9%]`. Sigmoid values need not sum to 100%. Changing one logit alters the other softmax probabilities even when their logits stay fixed. If an upstream listwise encoder recomputes all $h_i$, the other **logits** can also change.

![The same three logits produce different probability meanings under softmax and sigmoid.](assets/module-13/probability-rules.svg)

*Figure 2. Softmax distributes mass across exclusive choices; sigmoid assesses each label separately. Pause and predict: if logit A increases while B and C stay fixed, what happens to their probabilities in each rule?*

| Question semantics | Probability rule | Example training objective |
| --- | --- | --- |
| One of several choices | Softmax over valid options | Cross-entropy |
| Several labels can be true | Sigmoid per valid option | Binary cross-entropy with logits |
| One ordered grade (1–5) | Softmax over grades | Cross-entropy; optionally an ordinal scoring rule |
| Boolean as two explicit options | Two-option softmax | Cross-entropy |
| Boolean as one yes logit | Sigmoid | Binary cross-entropy with logits |

An ordinal task remains a single-choice distribution over *ordered* grades. The simple head does not itself enforce monotonicity or know that grade 5 is farther from 1 than grade 2; encode grade meaning and evaluate with an ordinal metric if that matters. A multi-label task is an extension of our educational model, not a claim that Laya's documented interface supports it.

## 5. Mask variable numbers of options

Batching pads shorter option lists to $K$. Let `option_mask[b,k]` be `True` exactly for a real option. Padded choices must receive zero softmax mass, and padded multi-label slots must contribute zero loss.

```python
from torch.nn import functional as F

def choice_loss(logits: torch.Tensor, labels: torch.Tensor,
                option_mask: torch.Tensor) -> torch.Tensor:
    # logits/mask: [B,K]; labels: [B], indexing real options
    if not bool(option_mask.any(dim=1).all()):
        raise ValueError("Each question needs a valid option")
    if not bool(option_mask.gather(1, labels[:, None]).all()):
        raise ValueError("A target points to padding")
    masked = logits.masked_fill(~option_mask, float("-inf"))
    return F.cross_entropy(masked, labels)

def multilabel_loss(logits: torch.Tensor, targets: torch.Tensor,
                    option_mask: torch.Tensor) -> torch.Tensor:
    # Mean across questions, then across real options within each question.
    counts = option_mask.sum(dim=1)
    if not bool((counts > 0).all()):
        raise ValueError("Each question needs a valid option")
    per_option = F.binary_cross_entropy_with_logits(
        logits, targets.float(), reduction="none"
    )
    return ((per_option * option_mask).sum(dim=1) / counts).mean()
```

For choice inference, apply softmax to `logits.masked_fill(~option_mask, -inf)`; each row needs a real option. For multi-label inference, apply sigmoid to the real logits and ignore padded positions. Do **not** feed `-inf` padded logits into binary cross-entropy: mask the finite per-option losses instead. The implementation above gives each question equal weight; averaging `logits[option_mask]` instead weights questions with more options more heavily.

PyTorch's [cross-entropy documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) expects raw logits, and its [binary cross-entropy with logits documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy_with_logits.html) likewise combines the activation and loss. During training, return logits from the model and pass them directly to the appropriate loss. For reporting, convert them to probabilities using the question's rule.

## 6. All valid options train the shared weights

For the linear scorer and one single-choice question, cross-entropy gives

$$\frac{\partial L}{\partial z_i}=p_i-y_i,\qquad \frac{\partial L}{\partial w}=\sum_{i\in V}(p_i-y_i)h_i.$$

Take $h_A=[1,0]$, $h_B=[0,1]$, $h_C=[1,1]$, $w=[0,0]$, $b=0$, and target A. Initially $p=[1/3,1/3,1/3]$. The weight gradient is $[-1/3,2/3]$. One gradient step with learning rate $0.1$ gives $w=[0.0333,-0.0667]$, so A's logit rises, B's falls, and C's becomes $-0.0333$. The [notebook](../notebooks/13-share-option-scoring.ipynb) calculates this step and checks the analytic gradient with finite differences.

The shared scalar bias cancels out of a softmax: adding the same $b$ to every valid logit leaves all probabilities unchanged. Thus its gradient under this pure choice loss is zero. Under sigmoid multi-label loss, the bias shifts each probability and can be useful. This observation concerns the **final shared scalar bias**; biases in earlier nonlinear layers can still matter.

## 7. Logit scale is not calibration

Models producing `[2,1,0]` and `[10,5,0]` rank three choices identically. Their top softmax probabilities are about `66.5%` and `99.3%`, respectively. Neither number establishes empirical reliability. Calibration asks whether, among comparable held-out predictions assigned a given probability, the outcome occurs at a matching rate. Measure accuracy alongside proper scoring rules such as negative log-likelihood and Brier score, plus task-appropriate calibration diagnostics. Temperature scaling can change probability sharpness without changing ranking, but it must be fitted on separate held-out data.

An optional cosine scorer normalizes $h_i$ and a learned weight direction before taking their dot product, then learns a logit scale. This limits how vector magnitude affects the score; it does **not** guarantee calibrated probabilities. [OpenAI's CLIP implementation](https://github.com/openai/CLIP/blob/main/clip/model.py) also uses normalized feature dot products and a learned scale, but CLIP compares image and text features, whereas this example scores contextual answer vectors against one learned direction.

## 8. Application and evaluation

For product reranking, ask a separate 1–5 relevance question about each retrieved product. Each product receives its own five-logit distribution, not one softmax across all products. With calibrated grade probabilities, an expected relevance score is $E[R]=\sum_{r=1}^{5}rP(R=r)$. For example, probabilities `[.01,.01,.03,.15,.80]` give `4.72`. The choice to rank by expected grade or another utility depends on the product objective.

To compare a linear head, LayerNorm plus linear head, MLP, and cosine head, keep upstream representations and training splits comparable. Report choice accuracy, multi-label metrics where relevant, ordinal ranked probability score, calibration, unseen-option performance, latency, and memory on stated hardware. A frozen-backbone comparison tests head capacity directly; an end-to-end comparison tests the whole trained system. These are proposed experiments, not measured results.

**Mental model:** the contextual stack constructs an option vector; one shared head turns each vector into a logit; the question schema and mask determine the probability and loss. The resulting probabilities still need held-out calibration evidence.

## Knowledge check

1. Why can an unseen option be scored without changing the final layer, and what remains unproven?
2. Why does a shared final bias disappear under choice softmax but matter under independent sigmoids?
3. How should padded options be handled differently for softmax and binary cross-entropy?
