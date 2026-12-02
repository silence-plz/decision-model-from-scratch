# Module 12 — Decision Transformer Layers

The backbone has already contextualized the state, question, and candidate text. We now have one vector per option. A decision Transformer lets those **option vectors** exchange information before a shared scoring head assigns logits. Its sequence length is the number of options, not the number of input tokens.

**Central idea:** candidate interactions can change an option's representation and raw score when the candidate set changes. Whether that helps a task must be measured.

## Learning objectives

- Explain what option-level attention adds to backbone contextualization.
- Trace Q, K, V, attention weights, residuals, and feed-forward shapes.
- Mask padded keys and discard padded query outputs.
- Implement a complete pre-norm decision block and stack two blocks.
- Test permutation equivariance and padding invariance of the option-level stack.

## 1. Why add another layer?

Consider a query for **red Nike running shoes** and four candidate products: red Nike casual shoes, blue Nike running shoes, red Adidas running shoes, and red Nike running shoes. A text backbone can already read every candidate in context. After gathering one marker representation for each candidate, a separate layer can learn comparisons among those four vectors. This is an educational architecture choice, not a claim that extra layers are always needed or that it exactly reproduces any particular model.

![Backbone token representations are gathered into option vectors, then refined by option-level attention before scoring.](assets/module-12/decision-flow.svg)

*Figure 1. Text tokens communicate in the backbone; extracted candidate vectors communicate in the decision layers. Pause and predict: can an existing option's raw score change when a new option is added? Yes, if attention changes its representation. Softmax normalization alone can change its probability without changing its raw score.*

An independent scorer computes each raw logit from its own option vector. A listwise scorer with option attention can change a raw logit in response to the other option vectors. That may help with comparative questions such as “which is cheapest?” or “which is second best?” It may be undesirable for an absolute relevance score that should be stable as competitors come and go. Evaluate both designs for the intended task.

## 2. Attention over options

For one example, let $H\in\mathbb{R}^{K\times D}$ be the option matrix. A single attention head learns projections $Q=HW_Q$, $K_m=HW_K$, and $V=HW_V$. (We write $K_m$ for the key matrix to distinguish it from option count $K$.) Its output is

$$
\operatorname{Attention}(Q,K_m,V)
=\operatorname{softmax}\!\left(\frac{QK_m^\top}{\sqrt{d_h}}+M\right)V,
$$

where $M$ excludes padded keys. The softmax runs across **key positions** in each query row. Every valid option may attend to itself and every other valid option; this is noncausal attention.

For a transparent two-dimensional example, take $h_A=[1,0]$, $h_B=[0,1]$, and $h_C=[1,1]$, with identity Q, K, and V projections. Then

$$
QK_m^\top=\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}.
$$

After division by $\sqrt{2}$, Option A's row-wise softmax is approximately `[0.401, 0.198, 0.401]`. Its attention output is approximately $[0.802,0.599]$. These are toy attention values before output projection, residual connection, and normalization. The [notebook](../notebooks/12-decision-transformer.ipynb) computes them rather than storing fabricated model outputs.

![Each query option weights valid key options; padded keys have zero attention weight.](assets/module-12/option-attention.svg)

*Figure 2. Rows correspond to queries and columns to keys. Pause and predict: is masking padded keys enough to make padded query outputs zero? No; discard or zero those outputs separately.*

## 3. Shapes and cost

For an example configuration of batch size $B=16$, maximum options $K=5$, width $D=768$, and $H=12$ heads, each head has $d_h=64$ features.

| Stage | Shape |
| --- | --- |
| Option input | `[16,5,768]` |
| Joint QKV projection | `[16,5,2304]` |
| Q, K, or V after head split | `[16,12,5,64]` |
| Attention weights | `[16,12,5,5]` |
| Combined attention output | `[16,5,768]` |
| FFN intermediate, expansion 4 | `[16,5,3072]` |
| Block output | `[16,5,768]` |

A global $512\times512$ attention matrix has $262{,}144$ query-key pairs per head; a $5\times5$ option matrix has $25$. The ratio is $10{,}485.76$. This compares attention-matrix entries only, **not** runtime, total FLOPs, or memory: projections, FFNs, padding, kernels, and hardware still matter. A small option count also means a decision layer does less sequence work than a same-width layer over all text tokens, but it adds parameters and latency that must be measured in the target environment.

With biased linear layers and two LayerNorms, one block at $D=768$ and expansion 4 has:

| Component | Parameters |
| --- | ---: |
| QKV projection | 1,771,776 |
| Attention output projection | 590,592 |
| FFN up projection | 2,362,368 |
| FFN down projection | 2,360,064 |
| Two LayerNorms | 3,072 |
| **Total per block** | **7,087,872** |

Two such blocks add **14,175,744** parameters, excluding type embeddings, scoring head, and backbone. The count follows from layer dimensions; it is not a benchmark. For example, QKV has $D(3D)+3D$ parameters.

## 4. Padding has two sides

Module 09 batches examples with different option counts. A Boolean `option_mask` has shape `[B,K]`, with `True` for real options. In PyTorch's [`scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), a Boolean `attn_mask` value of `True` **allows** that key. Shape `[B,1,1,K]` broadcasts over heads and queries. By contrast, [`nn.MultiheadAttention`'s `key_padding_mask`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) uses `True` to **ignore** a key. These API conventions should not be mixed.

Valid queries must not read padded keys. The padded query positions still produce outputs because attention computes a result at every query slot. Zero them after each attention and residual/FFN stage, and mask their final logits. Require at least one valid key per example; our decision examples normally have at least two. In the code below, `dropout_p` is zero in evaluation because PyTorch applies SDPA dropout according to that argument even when the enclosing module is in evaluation mode, as its [documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) states.

## 5. Implement option attention

The following code builds QKV projections and head reshaping explicitly, then uses PyTorch SDPA for the attention calculation. It assumes a recent PyTorch version with `torch.nn.functional.scaled_dot_product_attention`.

```python
import torch
from torch import nn
from torch.nn import functional as F

class OptionAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
        b, k, d = x.shape
        if option_mask.shape != (b, k) or option_mask.dtype != torch.bool:
            raise ValueError("option_mask must be Boolean [B,K]")
        if not bool(option_mask.any(dim=1).all()):
            raise ValueError("Each example needs a valid option")
        q, key, value = self.qkv(x).chunk(3, dim=-1)

        def split_heads(tensor):
            return tensor.reshape(b, k, self.num_heads, self.head_dim).transpose(1, 2)

        q, key, value = map(split_heads, (q, key, value))  # [B,H,K,Dh]
        allowed_keys = option_mask[:, None, None, :]       # [B,1,1,K]
        out = F.scaled_dot_product_attention(
            q, key, value, attn_mask=allowed_keys,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).reshape(b, k, d)
        out = self.out_proj(out)
        return out.masked_fill(~option_mask.unsqueeze(-1), 0.0)
```

## 6. Complete pre-norm block and stack

Attention mixes information **between** options. The feed-forward network (FFN) applies the same nonlinear transformation to **each** option. Residual connections preserve a path for the incoming representation:

$$
X_1=X+\operatorname{Dropout}(\operatorname{Attention}(\operatorname{LN}_1(X))),
$$

$$
X_2=X_1+\operatorname{Dropout}(\operatorname{FFN}(\operatorname{LN}_2(X_1))).
$$

Zero padded positions after each residual addition because biases and LayerNorm can produce nonzero values there.

```python
class DecisionTransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int = 768, num_heads: int = 12,
                 expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.attention = OptionAttention(hidden_dim, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, expansion * hidden_dim),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(expansion * hidden_dim, hidden_dim),
        )
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x, option_mask):
        keep = option_mask.unsqueeze(-1)
        x = x + self.residual_dropout(self.attention(self.norm1(x), option_mask))
        x = x.masked_fill(~keep, 0.0)
        x = x + self.residual_dropout(self.ffn(self.norm2(x)))
        return x.masked_fill(~keep, 0.0)

class DecisionTransformer(nn.Module):
    def __init__(self, hidden_dim: int = 768, num_heads: int = 12,
                 num_layers: int = 2, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecisionTransformerBlock(hidden_dim, num_heads, expansion, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, option_mask):
        for layer in self.layers:
            x = layer(x, option_mask)
        return x
```

For a standalone test, choose small dimensions to make failures easy to inspect:

```python
torch.manual_seed(42)
model = DecisionTransformer(hidden_dim=8, num_heads=2, dropout=0.0).eval()
x = torch.randn(2, 4, 8)
mask = torch.tensor([[True, True, False, False],
                     [True, True, True, False]])
with torch.no_grad():
    output = model(x, mask)
assert output.shape == x.shape
assert torch.isfinite(output).all()
assert torch.all(output[~mask] == 0)
```

To extend Module 11's `TypedDecisionModel`, create `self.decision_transformer` in `__init__` using the backbone width, then insert `options = self.decision_transformer(options, option_mask)` after `self.type_conditioner(...)` and before `self.scorer(...)`. Keep the final `masked_fill(~option_mask, -inf)` on logits. Use a head count that divides the actual backbone width. The type embedding from Module 11 is one possible conditioning input; option attention does not require it.

## 7. Two invariance checks

No new option-position embedding is added in the decision stack. At deterministic evaluation, if the **already extracted option vectors** and mask are permuted together, output vectors permute the same way. This is permutation *equivariance*. The full text-to-options model need not have this property because the backbone saw option order and positions in its input.

Padding invariance means valid outputs should stay the same if arbitrary padded slots are appended and masked. Run both checks on the block above:

```python
perm = torch.tensor([2, 0, 3, 1])
with torch.no_grad():
    shuffled = model(x[:, perm], mask[:, perm])
    padded = torch.cat((x, torch.randn(2, 3, 8)), dim=1)
    padded_mask = torch.cat((mask, torch.zeros(2, 3, dtype=torch.bool)), dim=1)
    padded_output = model(padded, padded_mask)
assert torch.allclose(shuffled, output[:, perm], atol=1e-5, rtol=1e-5)
assert torch.allclose(padded_output[:, :4], output, atol=1e-5, rtol=1e-5)
```

Different kernels may produce small floating-point differences. These checks detect common mask and position mistakes; they do not establish semantic correctness of a trained model. For Score questions, ordinal order must be represented by option text, the training objective, or an explicit ordinal feature. If an option's meaning relies only on its array position, a permutation-equivariant stack cannot recover that meaning by itself.

## 8. What to measure

Two decision layers are a starting choice. Compare zero, one, two, and more layers on held-out data, and include a parameter-matched FFN-only baseline to separate interaction benefits from extra capacity. Track Choice accuracy, Score ranked probability score, Noul accuracy, calibration, latency, and memory under a stated hardware and batch setup. Do not infer an end-to-end speedup from the small attention matrix. For high-impact actions, keep policy checks and human review outside the model.

The notebook provides a small standard-library reference calculation for attention, padding, option changes, equivariance, and parameter counts. It runs without downloading weights; PyTorch execution of the chapter's trainable block requires a PyTorch installation.

## Knowledge check

1. Why does masking keys alone leave padded query outputs to handle?
2. What changes when you add a new valid option to a listwise attention model?
3. Why does permutation equivariance of the decision stack not guarantee it for the entire model?

**Mental model:** the backbone reads text, the decision stack compares option vectors, and the scorer maps each refined vector to a logit. Masks define which options exist at every stage.
