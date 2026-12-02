"""One forward pass through the real Chun model, runnable as a file or module."""

import json
from pathlib import Path
import sys

# Direct file execution has no package context. Add the repository root so the
# same absolute imports work for `python chun/smoke_fp.py` and `python -m chun.smoke_fp`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chun.config.smoke import parse_smoke_args
from chun.data import DecisionExample, collate, encode_example


def examples_from_input(path):
    if path is None:
        return [
            DecisionExample("Red Nike running shoes", "What is the brand?",
                            ["Adidas", "Nike", "Other"], "choice"),
            DecisionExample("Blue Puma jacket", "Is the product blue?",
                            ["Yes", "No"], "noul"),
        ]
    raw = json.loads(path.read_text())
    rows = raw if isinstance(raw, list) else [raw]
    if not rows:
        raise ValueError("Input JSON must contain at least one example")
    return [DecisionExample(**row) for row in rows]


def show_shape(name):
    def hook(_module, _inputs, output):
        tensor = output.last_hidden_state if hasattr(output, "last_hidden_state") else output
        print(f"{name:<24} {tuple(tensor.shape)}")
    return hook


def main() -> None:
    config = parse_smoke_args()
    import torch

    torch.manual_seed(42)

    if config.model_dir is None:
        from transformers import AutoTokenizer
        from chun.model import Chun

        tokenizer = AutoTokenizer.from_pretrained(config.checkpoint)
        model = Chun(config.checkpoint).to(config.device).eval()
        max_length, temperature = config.max_length, 1.0
        print("Pretrained ModernBERT; Chun decision layers are untrained.")
    else:
        from chun.inference import ChunPredictor

        predictor = ChunPredictor.from_artifact(config.model_dir, device=config.device)
        model, tokenizer = predictor.model, predictor.tokenizer
        max_length, temperature = predictor.max_length, predictor.temperature
        print(f"Trained Chun artifact: {config.model_dir}")

    examples = examples_from_input(config.input_path)
    encoded = [encode_example(example, tokenizer, max_length) for example in examples]
    batch = collate(encoded, tokenizer.pad_token_id)
    batch = {name: tensor.to(config.device) for name, tensor in batch.items()}

    print(f"input_ids                {tuple(batch['input_ids'].shape)}")
    print(f"option_positions         {batch['option_positions'].tolist()}")
    print(f"option_mask              {batch['option_mask'].tolist()}")
    for row, example in enumerate(examples):
        positions = batch["option_positions"][row, :len(example.options)]
        if not bool((batch["input_ids"][row, positions] == tokenizer.mask_token_id).all()):
            raise AssertionError("An option position does not contain [MASK]")

    # Hooks observe the real forward call; they are removed immediately afterward.
    hooks = [
        model.backbone.register_forward_hook(show_shape("ModernBERT states")),
        model.question_type_embedding.register_forward_hook(show_shape("type vectors")),
        model.decision_transformer.register_forward_hook(show_shape("refined options")),
        model.scorer.register_forward_hook(show_shape("raw option scores")),
    ]
    for index, layer in enumerate(model.decision_transformer.layers, start=1):
        hooks.append(layer.register_forward_hook(show_shape(f"decision layer {index}")))
    try:
        with torch.inference_mode():
            logits = model(
                batch["input_ids"], batch["attention_mask"], batch["option_positions"],
                batch["option_mask"], batch["question_types"],
            )
            probabilities = (logits / temperature).softmax(-1)
    finally:
        for hook in hooks:
            hook.remove()

    if not bool((probabilities[~batch["option_mask"]] == 0).all()):
        raise AssertionError("A padded option received probability mass")
    if not bool(torch.allclose(probabilities.sum(-1), torch.ones_like(probabilities[:, 0]))):
        raise AssertionError("Probabilities do not sum to one")
    for row, example in enumerate(examples):
        values = probabilities[row, :len(example.options)].tolist()
        print({"question": example.question, "options": example.options,
               "logits": logits[row, :len(example.options)].tolist(),
               "probabilities": values,
               "predicted_option": example.options[max(range(len(values)), key=values.__getitem__)]})


if __name__ == "__main__":
    main()
