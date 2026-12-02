# Module 11 — Question-Type Embeddings

A decision model may answer an unordered choice, an ordered score, or a yes/no question with the same backbone. This chapter adds an explicit question-type signal to the option representations from Module 10. **Central idea:** a type embedding helps only if downstream computation can use it to change *relative* option scores.

## Learning objectives

- Look up one trainable vector per question type and broadcast it across options.
- Prove why adding that vector before a linear shared scorer leaves softmax probabilities unchanged.
- Build an option-dependent nonlinear scorer and mask padded options correctly.
- Distinguish architectural conditioning from type-specific training losses.
- Design an ablation that can test whether the extra signal helps.

## 1. Name the task explicitly

`Choice`, `Score`, and `Noul` are **Jev-style project conventions**, not universal names for decision tasks. Choice is an unordered set such as `Nike / Adidas / Puma / Other`. Score has ordered levels such as relevance `1–5`. Noul is a binary proposition such as `Yes / No`. An `Other` or escalation option is useful when a closed Choice set might omit the answer. These types do not themselves guarantee calibrated probabilities or safe actions.

The question and options may already reveal the type to a text backbone. A separate type ID gives the downstream model a compact, explicit signal. Whether that signal improves held-out performance is an empirical question.

```python
QUESTION_TYPES = {"choice": 0, "score": 1, "noul": 2}
```

The IDs are lookup indices, not numerical measures of similarity. For hidden width $D=768$, a table of three rows has shape `[3,768]` and $3\times768=2{,}304$ trainable values. The rows begin as parameters; training must give them useful behavior.

## 2. Lookup and broadcast

Let $H\in\mathbb{R}^{B\times K\times D}$ contain gathered option representations, with batch size $B$ and padded option width $K$. Let $t\in\{0,1,2\}^{B}$ contain one type ID per example. Looking up table $E\in\mathbb{R}^{3\times D}$ gives $E[t]\in\mathbb{R}^{B\times D}$. Insert an option axis and add:

$$
H'_{b,i,:}=H_{b,i,:}+E_{t_b,:}.
$$

![A type ID selects one embedding row, which is broadcast to every option in its example.](assets/module-11/type-broadcast.svg)

*Figure 1. Lookup changes `[B]` to `[B,D]`; `unsqueeze(1)` makes `[B,1,D]`, which broadcasts over options. Pause and predict: do two Score examples share the same learned row? Yes, though their option representations differ.*

For a four-dimensional toy example, the Choice row `[0.2,0.1,-0.3,0.5]` added to `[0.5,0.2,0.8,0.1]` gives `[0.7,0.3,0.5,0.6]`. These are illustrative numbers, not model outputs. Padded slots also receive the addition, so their logits must still be masked.

## 3. The linear-scoring trap

Module 10 scored each option with the same linear head, $z_i=w^\top h_i+b$. Adding the same type vector $e_t$ to every option yields

$$
z'_i=w^\top(h_i+e_t)+b=z_i+c_t,\qquad c_t=w^\top e_t.
$$

The value $c_t$ is identical for every valid option in an example. Softmax cancels this shared shift:

$$
\frac{\exp(z_i+c_t)}{\sum_j\exp(z_j+c_t)}
=\frac{\exp(z_i)}{\sum_j\exp(z_j)}.
$$

![Three logits receive the same shift, leaving their softmax probabilities unchanged.](assets/module-11/shared-shift.svg)

*Figure 2. A shared additive vector followed directly by a shared linear scorer cannot change relative probabilities. Pause and predict: will option cross-entropy train this type row through that path? Its gradient is zero in exact arithmetic.*

Logits `[3,1,0]` and `[8,6,5]` have identical softmax probabilities. These are scores, not calibrated confidence. The cancellation also holds with a fixed valid-option mask. Other objectives that use absolute logits can behave differently; this result concerns option softmax and its cross-entropy loss.

## 4. Let the type interact with each option

A nonlinear scorer can respond differently to each conditioned option:

$$
z_i=W_2\,\operatorname{GELU}\!\left(W_1(h_i+e_t)+b_1\right)+b_2.
$$

The nonlinearity makes the effect of $e_t$ depend on $h_i$. This *allows* relative scores to change; it does not guarantee a useful effect. A one-dimensional ReLU example shows why:

| Option value $h_i$ | $\operatorname{ReLU}(h_i)$ | $\operatorname{ReLU}(h_i+1)$ | Change |
| ---: | ---: | ---: | ---: |
| 2 | 2 | 3 | +1 |
| -1 | 0 | 0 | 0 |
| 0.5 | 0.5 | 1.5 | +1 |

| Combination | Formula | Effect with only a linear scorer |
| --- | --- | --- |
| Addition | $h_i+e_t$ | Shared shift; probabilities unchanged |
| Concatenation | $[h_i;e_t]$ | Type term is still a shared shift |
| Multiplication | $h_i\odot e_t$ | Can change relative scores |
| FiLM | $\gamma_t\odot h_i+\beta_t$ | Scale can change relative scores; shared bias cancels |

FiLM means *feature-wise linear modulation*. A learned scale can emphasize different features by type, but individual features have no guaranteed human-readable meaning. Our initial implementation uses addition and a nonlinear scorer.

## 5. Implement the conditioner

Small initial values are a starting hyperparameter, not a proven optimum.

```python
import torch
from torch import nn

class QuestionTypeEmbedding(nn.Module):
    def __init__(self, num_question_types: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_question_types, hidden_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, option_hidden: torch.Tensor,
                question_types: torch.Tensor) -> torch.Tensor:
        # option_hidden: [B,K,D]; question_types: [B]
        if option_hidden.ndim != 3 or question_types.shape != option_hidden.shape[:1]:
            raise ValueError("Expected option_hidden [B,K,D] and question_types [B]")
        type_hidden = self.embedding(question_types).unsqueeze(1)  # [B,1,D]
        return option_hidden + type_hidden                        # [B,K,D]
```

Broadcasting avoids explicitly repeating the type row. A padded vector set to zero before a biased scorer can still get a finite score, so masking logits after scoring is essential.

## 6. Integrate with gathered options

The following model uses the marker positions and option mask from Modules 09–10. It does not assume a particular backbone width. For a real checkpoint, `backbone` must return `.last_hidden_state` and expose `config.hidden_size`.

```python
class TypedDecisionModel(nn.Module):
    def __init__(self, backbone: nn.Module, num_question_types: int = 3,
                 freeze_backbone: bool = False):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        d = backbone.config.hidden_size
        self.type_conditioner = QuestionTypeEmbedding(num_question_types, d)
        self.scorer = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)
        )
        if freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, input_ids, attention_mask, option_positions,
                option_mask, question_types):
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state                                      # [B,L,D]
        indices = option_positions.unsqueeze(-1).expand(
            -1, -1, hidden.shape[-1]
        )
        options = hidden.gather(1, indices)                     # [B,K,D]
        options = self.type_conditioner(options, question_types)
        logits = self.scorer(options).squeeze(-1)               # [B,K]
        return logits.masked_fill(~option_mask, float("-inf"))
```

`question_types` is integer `[B]`; `option_mask` is Boolean `[B,K]`. Each example needs at least one valid option, and supervised labels must point to valid slots. A frozen backbone limits adaptation to the marker task. For a pretrained checkpoint, use its matching tokenizer and validated input format.

At $D=768$, this conditioner and scorer add $2,304$ type parameters, $1,536$ LayerNorm parameters, $590,592$ in `Linear(768,768)`, and $769$ in `Linear(768,1)`: **595,201 total**. This excludes the backbone and later decision layers.

## 7. Where gradients go

For $h'_{bi}=h_{bi}+e_{t_b}$, the gradient for a type row accumulates across examples of that type and their options:

$$
\frac{\partial L}{\partial e_t}
=\sum_{b:t_b=t}\sum_i\frac{\partial L}{\partial h'_{bi}}.
$$

With a linear scorer and softmax cross-entropy, contributions cancel per example. With nonlinear interactions, they can sum to a nonzero value. A row unused in the current batch receives no *data gradient* from that batch; optimizer momentum or weight decay can still change parameters under some setups. The notebook compares both cases with finite differences.

## 8. Type embeddings and type-specific losses

An embedding changes the **forward computation**. A loss defines **what errors cost during training**. A Score question remains ordinal even with a type embedding: ordinary cross-entropy alone does not encode the distance between levels 1 and 5. Ranked probability score (RPS) or another ordinal objective can express that distance. Choice may use multiclass cross-entropy; Noul may use two-class cross-entropy. Evaluate thresholds using task costs, class balance, and held-out data.

Putting `Question type: Score` in input text is also valid. It adds tokens and affects the backbone; our embedding affects the post-backbone scorer. Compare no explicit type, text type, learned type, both, and FiLM while keeping data splits, backbone, scorer capacity, and evaluation protocol comparable. Report Choice accuracy, Score RPS, Noul accuracy, and calibration on held-out examples. This requires Score data; Module 10's synthetic dataset has only Choice and Noul.

## 9. Practice and knowledge check

The [companion notebook](../notebooks/11-question-type-embedding.ipynb) uses standard-library arithmetic so it runs without model weights. It checks broadcasting, softmax invariance, finite-difference gradients, nonlinear effects, and a type-swap intervention. Its scores are educational toy values, not trained-model predictions.

1. Why can an additive type vector fail to affect softmax probabilities?
2. Which part of FiLM can change relative scores through a linear head?
3. What must happen before a fixed embedding table can use a new type ID?

**Mental model:** lookup and broadcasting deliver a learned instruction vector to every option. An option-dependent operation must turn that instruction into different relative scores. A suitable loss and held-out evaluation establish whether the behavior is useful.
