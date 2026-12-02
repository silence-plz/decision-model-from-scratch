# Module 09 — Input Representation and Tokenization

A decision model receives a state, a question, and candidate answers. This module builds an input format that keeps those parts explicit, preserves every candidate during truncation, and supports batches with different sequence lengths and option counts.

## Learning objectives

- Represent each decision with a local option label.
- Use one marker position per candidate to gather its contextual representation.
- Keep token padding and candidate padding separate.
- Reserve space for the question and all options before truncating state text.
- Batch variable-length examples and mask padded options before softmax.

## 1. Put the task in the input

A fixed classifier stores its classes in its output layer. A candidate-based model supplies the answer choices in the input and scores each one with a shared scoring function.

| Field | Meaning | Example |
| --- | --- | --- |
| State | Context for the decision | Product: red running shoes |
| Question | What should be decided? | What is the brand? |
| Options | Candidate answers | Nike, Adidas, Puma, Other |
| Label | Correct option index in this example | `0` means Nike here |

The probability is conditional on the complete candidate set:

$$
P(o_i \mid s,q,O).
$$

An `Other` or escalation option is useful when the correct answer may be absent. Supporting variable numbers of candidates architecturally does not guarantee generalization to unseen candidates.

## 2. Question types

This project uses three question types. These names are project conventions, not universal terminology.

- **Choice:** unordered alternatives, such as Nike, Adidas, Puma, Other.
- **Score:** ordered alternatives, such as relevance levels 1–5.
- **Noul:** a binary yes/no decision.

The backbone and scoring head can be shared. Keep Score candidates in their meaningful order.

## 3. Marker-based option representations

An option may tokenize into several subwords. A marker gives the model one sequence position from which to gather an option representation:

```text
State: Product is a red running shoe.
Question: What is the brand?
Options:
[MASK] Nike
[MASK] Adidas
[MASK] Puma
[MASK] Other
```

Here `[MASK]` is used as a representation location, not as a request for masked-word prediction. Bidirectional attention lets each marker incorporate context from the sequence. Fine-tuning must still teach those representations to support the task.

![State and question precede candidate answers, each with its own marker position.](assets/module-09/option-markers.svg)

*Figure 1. Record marker positions during tokenization so the model can gather one hidden vector per option.*

**Pause and predict:** identical marker token IDs can produce different hidden vectors because their positions and surrounding text differ.

## 4. Two independent padding masks

Token length $L$ and candidate count $K$ vary independently, so pad them independently.

| Tensor | Shape | Purpose |
| --- | --- | --- |
| `attention_mask` | `[B, Lmax]` | Marks real tokens for the backbone |
| `option_mask` | `[B, Kmax]` | Marks real candidates for scoring |

Before softmax, replace each invalid option logit with negative infinity:

$$
z'_i = \begin{cases}z_i & \text{if option }i\text{ is valid},\\-\infty & \text{otherwise.}\end{cases}
$$

Padded options then receive zero probability. The attention mask and option mask solve different problems.

![Batch padding shown on separate token and option axes, each with its own validity mask.](assets/module-09/two-padding-masks.svg)

*Figure 2. Token positions use `attention_mask`; candidate slots use `option_mask`.*

## 5. Preserve candidates during truncation

Generic truncation of one formatted string can remove trailing options. Tokenize components separately, reserve space for special tokens, the question, and every candidate, then truncate only the state. If the fixed part does not fit, raise an error instead of silently changing the decision problem.

```python
def truncate_state(state_ids, fixed_length, max_length):
    # fixed_length includes special tokens, question, and every complete option.
    state_budget = max_length - fixed_length
    if state_budget < 0:
        raise ValueError("Question and options exceed max_length")
    return state_ids[:state_budget]
```

Here is the example structure. The label is local to the example: index zero may mean Nike in one example and Yes in another.

```python
from dataclasses import dataclass
from typing import Literal

QuestionType = Literal["choice", "score", "noul"]
QUESTION_TYPES = {"choice": 0, "score": 1, "noul": 2}

@dataclass
class DecisionExample:
    state: str
    question: str
    options: list[str]
    question_type: QuestionType
    label: int | None = None

def validate_example(example):
    if example.question_type not in QUESTION_TYPES:
        raise ValueError("Unknown question type")
    if len(example.options) < 2:
        raise ValueError("At least two options are required")
    if example.question_type == "noul" and len(example.options) != 2:
        raise ValueError("Noul requires exactly two options")
    if example.label is not None and not 0 <= example.label < len(example.options):
        raise ValueError("Label must be a local option index")
```

## 6. Encode and record marker positions

This simplified Hugging Face tokenizer routine uses checkpoint-defined special token IDs. It adds one mask marker before each candidate and records the marker index as it constructs the sequence.

```python
def encode_example(example, tokenizer, max_length):
    validate_example(example)
    mask_id = tokenizer.mask_token_id
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    if None in (mask_id, cls_id, sep_id, pad_id):
        raise ValueError("Tokenizer must define MASK, CLS, SEP, and PAD")

    def encode(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        reserved = {mask_id, cls_id, sep_id, pad_id}
        if any(token_id in reserved for token_id in ids):
            raise ValueError("Text contains a reserved structural token")
        return ids

    prefix = encode("State: ")
    state = encode(example.state)
    question = encode("\\nQuestion: " + example.question)
    options_prefix = encode("\\nOptions:\\n")
    option_ids = [[mask_id] + encode(" " + option) for option in example.options]
    fixed = 2 + len(prefix) + len(question) + len(options_prefix)
    fixed += sum(len(ids) for ids in option_ids)
    budget = max_length - fixed
    if budget < 0:
        raise ValueError("Question and options exceed max_length")

    input_ids = [cls_id] + prefix + state[:budget] + question + options_prefix
    positions = []
    for ids in option_ids:
        positions.append(len(input_ids))
        input_ids.extend(ids)
    input_ids.append(sep_id)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "option_positions": positions,
        "question_type": QUESTION_TYPES[example.question_type],
        "label": example.label,
    }
```

## 7. Collate variable lengths and option counts

Sequences pad to `Lmax`; marker positions pad to `Kmax`. The option mask identifies which positions are real.

```python
import torch

def collate(examples, pad_token_id):
    if not examples:
        raise ValueError("Cannot collate an empty batch")
    batch_size = len(examples)
    max_length = max(len(ex["input_ids"]) for ex in examples)
    max_options = max(len(ex["option_positions"]) for ex in examples)
    input_ids = torch.full((batch_size, max_length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
    positions = torch.zeros((batch_size, max_options), dtype=torch.long)
    option_mask = torch.zeros((batch_size, max_options), dtype=torch.bool)
    question_types = torch.empty(batch_size, dtype=torch.long)
    labels = torch.full((batch_size,), -100, dtype=torch.long)

    for row, ex in enumerate(examples):
        length, count = len(ex["input_ids"]), len(ex["option_positions"])
        input_ids[row, :length] = torch.tensor(ex["input_ids"])
        attention_mask[row, :length] = 1
        positions[row, :count] = torch.tensor(ex["option_positions"])
        option_mask[row, :count] = True
        question_types[row] = ex["question_type"]
        if ex["label"] is not None:
            labels[row] = ex["label"]
    return {"input_ids": input_ids, "attention_mask": attention_mask,
            "option_positions": positions, "option_mask": option_mask,
            "question_types": question_types, "labels": labels}
```

PyTorch cross-entropy ignores target `-100` by default. Skip supervised loss if the whole batch has no labels.

## 8. Gather option representations and mask scores

Given backbone hidden states `[B,L,D]`, gather at recorded positions to obtain `[B,Kmax,D]`. Zeroing padded vectors helps diagnostics, but does not replace masking logits because a scoring head may have a bias.

```python
# hidden: [B, L, D]
B, L, D = hidden.shape
indices = batch["option_positions"].unsqueeze(-1).expand(-1, -1, D)
option_hidden = torch.gather(hidden, dim=1, index=indices)
option_hidden = option_hidden.masked_fill(
    ~batch["option_mask"].unsqueeze(-1), 0.0
)
logits = scorer(option_hidden).squeeze(-1)
logits = logits.masked_fill(~batch["option_mask"], float("-inf"))
probabilities = logits.softmax(dim=-1)
```

Shapes are `hidden: [B,L,D]`, `option_hidden: [B,Kmax,D]`, and `probabilities: [B,Kmax]`. Valid probabilities in each row sum to one; padded slots receive zero.

## 9. Option order and checks

Sequence positions mean the model is not guaranteed to be invariant to candidate order. Randomly permute unordered Choice candidates during training and update the label index. Preserve Score order. Measure order sensitivity on held-out examples; augmentation alone does not guarantee invariance.

Before training, verify that labels point to valid candidates, markers survive truncation, every recorded marker position contains the mask token, valid probabilities sum to one, and padded candidates receive zero probability.

## Mental model

```text
state + question + candidates
             ↓ tokenize; reserve candidate space
sequence with one marker per option
             ↓ backbone
token states [B,L,D]
             ↓ gather marker positions
option states [B,K,D]
             ↓ shared scorer + option mask
distribution over valid candidates
```

The attention mask handles padded tokens; the option mask handles padded candidates.

## Knowledge check

1. Why is a label local to an example rather than a global class ID?
2. What can go wrong if truncation removes a candidate?
3. Why do we need both masks?
4. Why is zeroing a padded vector insufficient to exclude its score?
5. Why must shuffling candidates also update the label?

The companion notebook, [09-input-representation.ipynb](../notebooks/09-input-representation.ipynb), demonstrates the same batching and masking logic with a deterministic simulation.
