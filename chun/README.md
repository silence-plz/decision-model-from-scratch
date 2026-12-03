# Chun

`chun/` implements the inference architecture covered through [Module 12](../docs/12-decision-transformer.md). Its input is a state, an explicit question, a question type, and a local set of candidate answers. It produces a probability distribution over those candidates without autoregressive answer decoding.

## Code layout

| Path | Responsibility |
| --- | --- |
| `config/` | Checkpoint, architecture, and smoke-run settings |
| `data/` | Decision schema, encoding, and batching |
| `model/` | ModernBERT wrapper and option-level Transformer |
| `training/` | Supervised loss and training loop |
| `evaluation/` | Calibration, metrics, and review policy |
| `inference/` | Load a saved artifact and predict |
| `smoke_fp.py` | One real-model forward-pass check |

The short `train.py` and `predict.py` files preserve their command-line entry points. See [commands.md](../commands.md) for setup, training, dashboard, and inference commands.

## Architecture

```text
state + question + [MASK] option ...  → ModernBERT encoder [B,L,D]
recorded marker positions             → option vectors [B,K,D]
question-type embedding               → conditioned option vectors [B,K,D]
two option Transformer blocks         → option-to-option attention [B,K,D]
shared LayerNorm/Linear/GELU/Linear   → logits [B,K]
option mask + softmax                  → probabilities over real options
```

This uses the educational architecture in the chapters. It does not claim to reproduce an unpublished vendor model. ModernBERT weights are pretrained; the type embedding, option Transformer, and scorer start random. **Predictions have no learned decision skill until trained and evaluated.** The synthetic trainer is an architecture exercise, not evidence of real-world accuracy.

## Install and run

From the repository root:

```sh
make -C chun setup
make -C chun train
make -C chun dashboard
```

The default checkpoint is `answerdotai/ModernBERT-base`; the first run downloads its weights. Use `--fine-tune` to update the encoder as well as the new layers. The default freezes the encoder and trains the question-type embedding, decision Transformer, and scorer. `--max-length` defaults to 128 for the synthetic task; `encode_example` raises if a complete question and its options do not fit. Training logs scalars to TensorBoard through PyTorch; the TensorFlow package is not required.

Each run creates a unique directory under `runs/chun/` with TensorBoard events, `config.json`, and an `artifact/` containing `chun.pt`, `metadata.json`, and the matching tokenizer/backbone configuration. The run directory is ignored by Git. Use `--output-dir` to save the inference artifact elsewhere.

For task data, supply separate labeled JSONL files. A validation split gives a held-out curve during training; calibration fits temperature after training; test is used once at the end:

```sh
make -C chun train TRAIN_ARGS="--train-jsonl /path/to/train.jsonl \
  --validation-jsonl /path/to/validation.jsonl \
  --calibration-jsonl /path/to/calibration.jsonl \
  --test-jsonl /path/to/test.jsonl"
```

Each line has the `DecisionExample` fields. `label` is the **local index** into that line's options. Keep Score options in ordinal order, and keep examples derived from the same underlying item in only one split. Example:

```json
{"state":"Red Nike shoes","question":"What is the brand?","options":["Adidas","Nike","Other"],"question_type":"choice","label":1}
```

`make_splits` separates underlying product combinations into training, validation, calibration, and test groups. The dashboard records optimization, validation, calibration, and final test metrics. These are measured when you run it; no result is assumed here.

## Run inference

Create `request.json` with the same fields, omitting `label`, and run:

```sh
python -m chun.predict --model-dir /path/to/chun-model --input request.json
```

The command accepts one JSON object or an array of objects and returns each candidate's probability, the predicted index, and the predicted option. The Python API is:

```python
from chun.data import DecisionExample
from chun.predict import ChunPredictor

example = DecisionExample(
    state="Red Nike running shoes",
    question="What is the brand?",
    options=["Adidas", "Nike", "Other"],
    question_type="choice",
)
predictor = ChunPredictor.from_artifact("/path/to/chun-model")
result = predictor.predict([example])[0]
print(result)
```

The newly initialized decision layers require training before interpreting the probabilities. The artifact keeps the tokenizer and model configuration used for training together.

## Trace one full forward pass

[`smoke_fp.py`](smoke_fp.py) runs the actual Chun architecture, prints major tensor shapes and predictions, and checks marker positions and probability masks.

```sh
python -m chun.smoke_fp
# Or run the file directly:
python chun/smoke_fp.py
```

This loads the pretrained ModernBERT backbone and newly initialized decision layers. To trace a **trained** Chun model, use the artifact saved by `chun.train`:

```sh
python -m chun.smoke_fp --model-dir /path/to/chun-model
```

Pass `--input request.json` to trace your own example or an array of examples. The script is a forward-pass debugger; its printed probabilities should only be interpreted as trained forecasts when a suitable model artifact is loaded and evaluated.

For a closed candidate set that may omit the answer, include `Other` or escalate. `choose_action` in `evaluation/policy.py` provides a simple expected-cost review rule; its costs and review assumptions must be chosen for the actual task using held-out data. High-impact decisions also need deterministic policy checks and human review outside this model.

## What is implemented

| Chapters | Chun component |
| --- | --- |
| 01–03 | Softmax; hard and soft cross-entropy |
| 04–05 | Held-out temperature fit; accuracy, NLL, Brier, ECE |
| 06–07 | Normalized RPS for ordered Score rows; expected-cost review rule |
| 08–10 | ModernBERT joint encoding, marker positions, dynamic options, two masks |
| 11 | Learned Choice/Score/Noul type embedding and nonlinear shared scorer |
| 12 | Two pre-norm, non-causal option Transformer blocks with padded-key and padded-query masking |

Score options keep their order. Choice and Noul options may be shuffled with their local label updated. Option counts may vary across examples. The option Transformer adds no positional embedding; it is permutation equivariant over already-extracted vectors in evaluation mode. Reordering text options can still change ModernBERT's representations. A temperature can adjust output sharpness, but calibration and robustness must be measured; they are not properties guaranteed by this architecture.
