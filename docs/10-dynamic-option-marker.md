# Module 10 — Dynamic Option Representations

*Decision Models from Scratch · Module 10 of 36 · Phase 2: Architecture*

This chapter follows the Module 09 tokenizer and batching design. It develops the marker representation idea, compares joint and independent candidate encoding, derives the scoring gradients, and builds a first supervised model. The synthetic experiment is an architecture exercise, not evidence of production accuracy.

## Learning objectives

- Explain why a contextual marker can represent an option in its state and question.
- Compare marker, pooling, joint, and independent encoding choices.
- Derive how option-level loss updates the scoring head and Transformer.
- Implement and evaluate a variable-option decision model without confusing toy results with model evidence.

Module 09 defined the input encoding and batch collation functions used here.

Today, we'll understand the most interesting representation learning mechanism in our decision model.

**How does a simple `[MASK]` token become a representation of an entire decision option?**

We'll also explore alternative architectures, understand how gradients flow into ModernBERT and perform our first small supervised training experiment.

## 1. What exactly are we trying to learn?

Suppose our input is:

```text
State: Red Nike running shoes

Question: What is the brand?

Options:
[MASK] Nike
[MASK] Adidas
[MASK] Puma
```

ModernBERT produces three option representations, each containing 768 dimensions.

But what should these representations actually encode?

Ideally, each representation should contain information about:

- The product being evaluated.
- The question being asked.
- The meaning of the associated option.
- The relationship between the option and the product.
- Other available options.

*Conceptual representation. Information is distributed across the vector, not necessarily stored in separate dimensions.*

This is not simply an embedding of the word Nike.

It is an embedding of **Nike as a possible answer to this particular question, given this particular product.**

That distinction is fundamental.

## 2. Semantic embedding vs decision embedding

Since you already work with CLIP and SigLIP, let's compare these two approaches.

In CLIP-style retrieval, product and text embeddings are encoded independently and compared by cosine similarity. Here the state, question, and options enter one contextual encoder, followed by a shared scoring head.

Consider the option Red.

| Product         | Question                | Is Red a good answer? |
| --------------- | ----------------------- | --------------------- |
| Red Nike shoes  | What is the colour?     | Yes                   |
| Red Nike shoes  | What is the brand?      | No                    |
| Blue Nike shoes | What is the colour?     | No                    |
| Red Nike shoes  | Which colour is absent? | No                    |

The semantic meaning of Red remains the same.

But its usefulness as an answer changes dramatically.

Our decision model must learn these relationships.

This is why a decision model is closer to a contextual cross-encoder than a conventional dual-encoder retrieval model.

## 3. Why use `[MASK]` instead of `[CLS]`?

There are several ways to extract representations from ModernBERT.

Let's understand four possible approaches.

**Approach A — CLS pooling**

One representation for the entire input. We need an additional mechanism to score each dynamic option.

**Approach B — Mean pooling over option tokens**

Average the contextual token representations belonging to each option.

**Approach C — Dedicated MASK markers**

One dedicated contextual representation per option. This is our current approach.

**Approach D — Custom OPTION token**

Introduce a new token specifically designed for decision representations.

### Which approach is better?

| Method        | Advantage                  | Limitation                                                         |
| ------------- | -------------------------- | ------------------------------------------------------------------ |
| CLS pooling   | Simple                     | Does not directly provide one vector per option                    |
| Mean pooling  | No special marker required | Averages tokens rather than using a dedicated aggregation position |
| MASK marker   | Reuses a pretrained token  | Original pretraining objective was different                       |
| OPTION marker | Dedicated semantics        | New embedding needs adaptation                                     |

The advantage of `[MASK]` is that ModernBERT has already learned to construct contextual representations at masked positions during pretraining.

However, we should not assume that MASK is universally superior to mean pooling or a custom token. This is a useful architectural ablation for our research.

## 4. How does the MASK token collect information?

Let's understand this with a simplified attention example.

Consider only five tokens:

```text
Red  Nike  shoes  [MASK]  Nike
```

The fourth token is our option marker.

During attention, this token produces a Query vector. All five tokens produce Key and Value vectors.

The marker's attention output is:

$$
h_{\text{MASK}}=\sum_j \alpha_j V_j
$$

Suppose, for one attention head, we obtain the following hypothetical attention weights.

*Illustrative attention weights for one head, not actual ModernBERT measurements.*

Let's simplify the Value vectors to just two dimensions.

| Token | Value vector | Attention weight |
| ----- | ------------ | ---------------- |
| Red   | [1, 0]       | 0.05             |
| Nike  | [0, 2]       | 0.40             |
| Shoes | [1, 1]       | 0.10             |
| MASK  | [0, 0]       | 0.05             |
| Nike  | [0, 2]       | 0.40             |

The resulting attention vector is:

$$
h=0.05[1,0]+0.4[0,2]+0.1[1,1]+0.05[0,0]+0.4[0,2]
$$

$$
\boxed{h=[0.15,\ 1.7]}
$$

This is just one attention head in one layer.

The [ModernBERT configuration](https://huggingface.co/docs/transformers/model_doc/modernbert) specifies 12 attention heads, 22 layers, and a hidden size of 768 for the base model, along with output projections, residual connections, and feed-forward networks. Its alternating local and global attention means the all-token illustration above applies directly only to a global-attention layer.

Through these repeated transformations, the marker can gradually build a representation useful for making the decision.

Fine-tuning determines what information becomes useful.

## 5. The same option can have completely different representations

Imagine we have three inputs.

| State | Question | Option | Illustrative logit |
| --- | --- | --- | ---: |
| Red Nike shoes | What is the brand? | Nike | 3.2 |
| Blue Adidas shoes | What is the brand? | Nike | -2.1 |
| Red Nike shoes | Which brand is absent? | Nike | -1.5 |

*Hypothetical learned representations and logits. The same scoring head is used for all three examples.*

Notice that the option text never changes.

The word Nike remains Nike.

But its decision representation changes because the state and question change.

This is precisely the capability we want to learn.

## 6. Joint option encoding vs independent option encoding

There is another important architectural decision we need to make.

Should we encode all the options together or encode each option separately?

![Joint encoding places all options in one context, while independent encoding repeats the state and question.](assets/module-10/joint-vs-independent.png)

*Figure 1. Joint and independent option encoding. Pause and predict: which architecture lets one option affect another option's raw score?*

Joint encoding places all candidates in one sequence, while independent encoding repeats the context for each candidate. Independent sequences can share model weights and be batched in one model call.

Both architectures are valid.

But they have different properties.

| Property                  | Joint encoding             | Independent encoding                    |
| ------------------------- | -------------------------- | --------------------------------------- |
| Context repetition        | Once                       | For every option                        |
| Option interaction        | Yes                        | No                                      |
| Sequence length           | Longer                     | Shorter                                 |
| Adding another option     | Existing logits may change | Existing logits stay unchanged\*        |
| Permutation equivariance  | Not guaranteed             | Natural with shared independent scoring |
| Very large candidate sets | Potentially expensive      | Easier to split into batches            |

*Assuming deterministic inference and no cross-option layers. Normalized probabilities can still change after adding an option.*

Joint encoding is particularly interesting when the options need to be compared against one another.

Independent encoding can be useful for product reranking, where we may want each product's raw relevance score to remain stable regardless of the other retrieved products.

## 7. Computational trade-off

You might assume joint encoding is always faster because we only encode the context once.

But attention complexity is quadratic in sequence length for global attention.

Suppose:

- State and question contain $C$ tokens.
- Each option contains $M$ tokens, including its marker.
- There are $K$ options.

Joint encoding:

$$
L_{\text{joint}}=C+KM
$$

Independent encoding:

$$
L_{\text{independent}}=C+M
$$

Approximate global attention interactions:

$$
A_{\text{joint}}=(C+KM)^2
$$

$$
A_{\text{independent}}=K(C+M)^2
$$

## Encoding cost example

For $C=128$, $M=16$, and $K=5$:

| Measure | Joint | Independent |
| --- | ---: | ---: |
| Token positions processed | 208 | 720 |
| Theoretical global attention interactions per head | 43,264 | 103,680 |

The independent count is about 2.40 times the joint count for this example.

*Simplified theoretical calculation. Excludes padding, local attention, FFNs, GPU utilization, and kernel overhead.*

Try two experiments:

First, increase the context length while keeping the options short. Joint encoding becomes attractive because we avoid repeatedly processing the context.

Then, increase the number and length of options. Independent encoding can become cheaper in terms of global attention interactions.

For our initial Laya-style model, we'll use joint encoding.

## 8. How do we convert an option representation into a score?

Suppose, for simplicity, our option embeddings contain only four dimensions.

$$
h_{\text{Nike}}=[0.8,0.2,0.9,0.1]
$$

$$
h_{\text{Adidas}}=[0.1,0.7,0.2,0.8]
$$

$$
h_{\text{Puma}}=[0.2,0.5,0.1,0.6]
$$

Our scoring head contains a trainable weight vector:

$$
w=[1,-1,2,-1]
$$

We calculate:

$$
z_i=w^\top h_i+b
$$

Assuming bias is zero:

| Option | Dot product           | Logit |
| ------ | --------------------- | ----- |
| Nike   | 0.8 − 0.2 + 1.8 − 0.1 | 2.3   |
| Adidas | 0.1 − 0.7 + 0.4 − 0.8 | -1.0  |
| Puma   | 0.2 − 0.5 + 0.2 − 0.6 | -0.7  |

After softmax (rounded):

| Option | Probability |
| --- | ---: |
| Nike | 92.0% |
| Adidas | 3.4% |
| Puma | 4.6% |

These are softmax values from illustrative logits. They are not empirical confidence estimates; calibration would require held-out data.

We used the same weight vector for all three options.

The scoring head doesn't contain a separate weight vector specifically for Nike or Adidas.

It learns how to evaluate an option representation, regardless of which option it represents.

## 9. Where do the gradients go?

This is the most important mathematical section today.

Suppose our model predicts:

$$
p=[0.6,0.3,0.1]
$$

The correct answer is Nike.

$$
y=[1,0,0]
$$

From our earlier modules, we know the cross-entropy gradient with respect to logits is:

$$
\frac{\partial L}{\partial z}=p-y
$$

Therefore:

$$
\frac{\partial L}{\partial z} =[-0.4,0.3,0.1]
$$

But our logits were generated using:

$$
z_i=w^\top h_i+b
$$

So what happens to the option embeddings?

Using the chain rule:

$$
\boxed{ \frac{\partial L}{\partial h_i} =(p_i-y_i)w }
$$

Let's use a simplified two-dimensional scoring weight:

$$
w=[2,-1]
$$

The resulting gradients are:

| Option | Logit gradient | Embedding gradient |
| ------ | -------------- | ------------------ |
| Nike   | -0.4           | [-0.8, 0.4]        |
| Adidas | 0.3            | [0.6, -0.3]        |
| Puma   | 0.1            | [0.2, -0.1]        |

Gradient descent will encourage the correct option's representation to move in a direction that increases its score and the incorrect options to move in directions that decrease their scores.

Illustrative gradient-descent directions if option embeddings were directly trainable and the scoring weights were fixed.

In our actual model, these embeddings are not independent trainable parameters. They are outputs of ModernBERT.

Therefore, the gradients flow further backward into the Transformer.

## 10. Does only the MASK token receive gradients?

This is a subtle but important question.

We extract only the MASK hidden representations when calculating the loss.

Does that mean the remaining tokens don't contribute to training?

**No.**

At the final hidden-state tensor, only the selected marker positions receive direct gradients from the option scoring head.

![Gradients from option scores pass through marker positions and earlier contextual attention layers.](assets/module-10/gradient-flow.png)

*Figure 2. Gradient paths through the shared scorer and backbone. Pause and predict: which parameters have gradients when the backbone is frozen?*

However, the marker representations depend on other tokens through attention.

Therefore, gradients can flow through those interactions into the representations of other tokens in earlier layers and into the shared Transformer parameters.

This is how the entire backbone can learn to become better at decision-making.

We don't need a separate supervision signal for every input token.

## Practical implementation

## 11. Implement our first trainable decision model

We reuse `DecisionExample`, `encode_example`, and `collate` from Module 09. The companion notebook includes equivalent standalone encoding and collation code. Use the same ModernBERT checkpoint for the tokenizer and backbone.

Today, we'll add a minimal trainable neural network.

No additional Transformer layers yet. No question-type embeddings. No RLCD.

Just the simplest possible architecture that allows us to test the central idea.

```python
import torch
from torch import nn
from transformers import AutoModel

class SimpleDecisionModel(nn.Module):
    def __init__(self, checkpoint, freeze_backbone=True):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(checkpoint)
        self.scorer = nn.Linear(self.backbone.config.hidden_size, 1)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, input_ids, attention_mask, option_positions, option_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # hidden: [B, L, D]; option_positions and option_mask: [B, K]
        indices = option_positions.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        option_hidden = hidden.gather(dim=1, index=indices)  # [B, K, D]
        logits = self.scorer(option_hidden).squeeze(-1)      # [B, K]
        return logits.masked_fill(~option_mask, float("-inf"))
```

### Tensor shapes

Assume batch size 8, maximum input length 128 and five options.

| Operation             | Output shape    |
| --------------------- | --------------- |
| Input IDs             | `[8, 128]`      |
| ModernBERT            | `[8, 128, 768]` |
| Gather option markers | `[8, 5, 768]`   |
| Shared linear scorer  | `[8, 5, 1]`     |
| Squeeze               | `[8, 5]`        |
| Option masking        | `[8, 5]`        |
| Softmax               | `[8, 5]`        |

That's our first complete trainable decision architecture.

## 12. How many new parameters have we introduced?

Our scoring head is:

```python
nn.Linear(768, 1)
```

Therefore:

$$
768\times1+1=769
$$

The [checkpoint model card](https://huggingface.co/answerdotai/ModernBERT-base) lists about 149 million parameters for ModernBERT-base. With the backbone frozen, only the 769 scoring-head parameters are trainable.

The interesting question is whether we can learn meaningful decisions by training only these 769 parameters.

If this works reasonably well, it suggests that ModernBERT already contains useful decision-related information in its contextual representations.

If it doesn't, we may need additional layers or backbone fine-tuning.

## 13. Create our first synthetic training dataset

We'll create a simple dataset containing product descriptions and questions about their attributes.

For example:

| State               | Question                  | Options                | Answer |
| ------------------- | ------------------------- | ---------------------- | ------ |
| Red Nike shoes      | What is the brand?        | Puma, Nike, Adidas     | Nike   |
| Blue Adidas T-shirt | What is the colour?       | Red, Green, Blue       | Blue   |
| Green Puma shoes    | What is the product type? | Shoes, T-shirt, Jacket | Shoes  |
| Red Adidas jacket   | Is the product blue?      | Yes, No                | No     |

We will randomize option order so that the model cannot simply learn to select the first option.

```python
import random
from itertools import product

BRANDS = ["Nike", "Adidas", "Puma", "Reebok"]
COLORS = ["Red", "Blue", "Green", "Black"]
PRODUCTS = ["Shoes", "T-shirt", "Jacket"]

def make_example(attributes, rng):
    brand, color, item = attributes
    state = f"{color} {brand} {item}"
    task = rng.choice(["brand", "color", "product", "boolean"])
    if task == "brand":
        question, options, answer, question_type = "What is the brand?", BRANDS.copy(), brand, "choice"
    elif task == "color":
        question, options, answer, question_type = "What is the colour?", COLORS.copy(), color, "choice"
    elif task == "product":
        question, options, answer, question_type = "What is the product type?", PRODUCTS.copy(), item, "choice"
    else:
        asked_color = rng.choice(COLORS)
        question = f"Is the product {asked_color}?"
        options = ["Yes", "No"]
        answer = "Yes" if color == asked_color else "No"
        question_type = "noul"
    rng.shuffle(options)
    return DecisionExample(state, question, options, question_type, options.index(answer))
```

We deliberately start with simple questions because we want to verify the architecture before introducing complex reasoning.

Every synthetic example includes its correct answer among the options. Real candidate sets can omit the right answer; add `Other` or an escalation path before using this design for such decisions.

## 14. Construct a meaningful train/test split

Instead of generating random examples and then splitting them, let's split the underlying product combinations first.

Otherwise, the same product descriptions might appear in both training and testing.

```python
rng = random.Random(42)
combinations = list(product(BRANDS, COLORS, PRODUCTS))
rng.shuffle(combinations)
split = int(0.8 * len(combinations))
train_combinations, test_combinations = combinations[:split], combinations[split:]
train_examples = [make_example(rng.choice(train_combinations), rng) for _ in range(1000)]
test_examples = [make_example(rng.choice(test_combinations), rng) for _ in range(200)]
```

Our dataset contains 48 possible underlying product combinations.

The model will train on 38 combinations and be tested on the remaining 10.

This tests a small amount of compositional generalization rather than simply testing memorized product descriptions.

It does not yet test generalization to unseen brands, unfamiliar question types or real-world product data.

## 15. Create the DataLoader

```python
from torch.utils.data import DataLoader

from functools import partial
from transformers import AutoTokenizer

checkpoint = "answerdotai/ModernBERT-base"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
train_data = [encode_example(ex, tokenizer, max_length=128) for ex in train_examples]
test_data = [encode_example(ex, tokenizer, max_length=128) for ex in test_examples]
batch_collator = partial(collate, pad_token_id=tokenizer.pad_token_id)
train_loader = DataLoader(train_data, batch_size=16, shuffle=True, collate_fn=batch_collator)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False, collate_fn=batch_collator)
```

Notice that we are tokenizing everything before training. For this small dataset, it keeps the training loop simple.

## 16. Train only the scoring head

Let's start with a completely frozen ModernBERT backbone.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
model = SimpleDecisionModel(checkpoint="answerdotai/ModernBERT-base", freeze_backbone=True).to(device)
optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
```

Create a small helper function:

```python
def forward_batch(model, batch):
    return model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        option_positions=batch["option_positions"],
        option_mask=batch["option_mask"],
    )
```

Now the actual training loop.

```python
import torch.nn.functional as F

for epoch in range(5):
    model.train()
    total_loss = correct = total = 0
    for batch in train_loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        logits = forward_batch(model, batch)
        labels = batch["labels"]
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        count = labels.numel()
        total_loss += loss.item() * count
        correct += (logits.argmax(-1) == labels).sum().item()
        total += count
    print({"epoch": epoch + 1, "loss": total_loss / total, "accuracy": correct / total})
```

This is ordinary supervised learning.

We haven't used any reinforcement learning, and yet we are already training a general-purpose dynamic-option decision architecture.

## 17. Evaluate our model

```python
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    random_correct = 0.0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = forward_batch(model, batch)
        labels = batch["labels"]
        correct += (logits.argmax(-1) == labels).sum().item()
        total += labels.numel()
        random_correct += (1 / batch["option_mask"].sum(-1).float()).sum().item()
    return {"accuracy": correct / total, "random_baseline": random_correct / total}

print(evaluate(model, test_loader))
```

Why are we calculating the random baseline separately?

Because different questions contain different numbers of options.

| Number of options | Random accuracy |
| ----------------- | --------------- |
| 2                 | 50%             |
| 3                 | 33.3%           |
| 4                 | 25%             |
| 5                 | 20%             |

We cannot use a single fixed random baseline when our option counts vary.

We should also eventually measure a majority-answer baseline, especially for Boolean questions where Yes and No may be imbalanced.

## 18. Experiment — Frozen vs full fine-tuning

Now repeat the experiment with:

```python
model = SimpleDecisionModel(checkpoint=checkpoint, freeze_backbone=False).to(device)
optimizer = torch.optim.AdamW([
    {"params": model.backbone.parameters(), "lr": 2e-5},
    {"params": model.scorer.parameters(), "lr": 1e-3},
])
```

We use a smaller learning rate for the pretrained backbone and a larger learning rate for the newly initialized scoring head.

The backbone already contains useful language representations. We want to adapt them rather than unnecessarily destroy them.

On a T4, start with batch size 8 and sequence length 128 for full fine-tuning; reduce batch size if memory is insufficient. Mixed precision and gradient accumulation can be explored separately.

### Our first architecture ablation

Experiment A freezes ModernBERT and trains the 769-parameter scoring head. Experiment B trains both the encoder and scoring head.

Keep the dataset and evaluation split identical for both experiments.

For each run, record train and test accuracy, test cross-entropy, training time, peak GPU memory, and trainable parameter count. The frozen run has 769 trainable parameters; calculate the count from the model for full fine-tuning. No measured results are supplied here.

This will help us understand how much adaptation is actually necessary.

## 19. Verify that gradients reach the backbone

Let's directly inspect gradients after a backward pass.

Run this after `loss.backward()` and before `optimizer.step()` or clearing gradients:

```python
print("Scoring head gradient:", model.scorer.weight.grad.norm().item())
backbone_gradients = [
    parameter.grad.detach().float().norm().item()
    for parameter in model.backbone.parameters()
    if parameter.grad is not None
]
print("Backbone parameters with gradients:", len(backbone_gradients))
```

Expected behavior:

| Experiment       | Scoring head gradients | Backbone gradients |
| ---------------- | ---------------------- | ------------------ |
| Frozen backbone  | Present                | Absent             |
| Full fine-tuning | Present                | Present            |

This verifies that supervision applied to option scores can propagate into the pretrained encoder.

## 20. How could this help our e-commerce embedding work?

Imagine we retrieve 100 products using SigLIP for the query:

**"Red Nike running shoes for men"**

Our first-stage retrieval model measures overall semantic similarity.

But our decision model could ask more specific questions about each retrieved product.

| Question                             | Options       |
| ------------------------------------ | ------------- |
| Does the brand match?                | Yes, No       |
| Does the colour match?               | Yes, No       |
| Does the product category match?     | Yes, No       |
| Is this product intended for men?    | Yes, No       |
| How relevant is the product overall? | 1, 2, 3, 4, 5 |

Instead of relying entirely on a single cosine similarity, we can learn question-conditioned relevance representations.

Conceptually, SigLIP could retrieve candidates and a future multimodal decision model could assess brand, colour, and category before reranking. Our current implementation is text-only; the example does not provide measured probabilities.

This could be particularly useful for addressing hard negatives that are semantically similar but violate a specific customer requirement.

A blue Nike running shoe might have high embedding similarity to a red Nike running shoe, but a question-conditioned decision model could explicitly evaluate the colour mismatch.

Whether it actually improves retrieval quality will need to be measured using metrics such as NDCG@10 and attribute-level relevance.

## 21. Future research experiments

Once our complete architecture is ready, I want us to investigate these five representation strategies.

| Model | Representation strategy                    |
| ----- | ------------------------------------------ |
| A     | Independent cross-encoder with CLS pooling |
| B     | Joint encoding with option mean pooling    |
| C     | Joint encoding with MASK markers           |
| D     | Joint encoding with custom OPTION markers  |
| E     | MASK markers + additional decision layers  |

We'll evaluate accuracy, calibration, unseen-option generalization, option-order sensitivity, inference latency and GPU memory.

We are choosing MASK markers and joint encoding as a simple starting point. Their relative quality requires the proposed ablation.

Today's training code has not been executed on a T4 here. The synthetic dataset is intentionally small and repetitive; its results should be treated as an architecture sanity check rather than evidence of real-world decision-making ability.
