"""Small reproducible architecture exercise; metrics are measured when run."""

import argparse
from dataclasses import asdict
from functools import partial
from itertools import product
import json
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ..config import DEFAULT_ARCHITECTURE, DEFAULT_CHECKPOINT, DEFAULT_TRAIN_MAX_LENGTH
from ..data import DecisionExample, collate, encode_example
from ..evaluation import diagnostics, fit_temperature, softmax
from ..model import Chun
from .objectives import decision_loss

BRANDS = ["Nike", "Adidas", "Puma", "Reebok"]
COLORS = ["Red", "Blue", "Green", "Black"]
PRODUCTS = ["Shoes", "T-shirt", "Jacket"]
SCORES = ["1 - Irrelevant", "2 - Slight", "3 - Moderate", "4 - High", "5 - Exact"]


def make_example(attributes, rng: random.Random) -> DecisionExample:
    brand, color, item = attributes
    state = f"{color} {brand} {item}"
    task = rng.choice(("brand", "color", "product", "boolean", "score"))
    if task == "brand":
        question, options, answer, kind = "What is the brand?", BRANDS + ["Other"], brand, "choice"
    elif task == "color":
        question, options, answer, kind = "What is the colour?", COLORS + ["Other"], color, "choice"
    elif task == "product":
        question, options, answer, kind = "What is the product type?", PRODUCTS + ["Other"], item, "choice"
    elif task == "boolean":
        asked = rng.choice(COLORS)
        question = f"Is the product {asked}?"
        options, answer, kind = ["Yes", "No"], "Yes" if color == asked else "No", "noul"
    else:
        asked_brand, asked_color = rng.choice(BRANDS), rng.choice(COLORS)
        question = f"How well does the product match {asked_color} {asked_brand} {item}?"
        options = SCORES.copy()
        level = 1 + 2 * (color == asked_color) + 2 * (brand == asked_brand)
        answer, kind = options[level - 1], "score"
    options = options.copy()
    if kind != "score":
        rng.shuffle(options)
    return DecisionExample(state, question, options, kind, options.index(answer))


def make_splits(seed: int = 42):
    rng = random.Random(seed)
    combinations = list(product(BRANDS, COLORS, PRODUCTS))
    rng.shuffle(combinations)
    train_combos, calibration_combos, test_combos = combinations[:32], combinations[32:40], combinations[40:]
    def sample(group, count):
        return [make_example(rng.choice(group), rng) for _ in range(count)]
    return sample(train_combos, 320), sample(calibration_combos, 80), sample(test_combos, 80)


def read_jsonl(path: Path) -> list[DecisionExample]:
    examples = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            example = DecisionExample(**json.loads(line))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        if example.label is None:
            raise ValueError(f"{path}:{line_number}: training and evaluation rows require a label")
        examples.append(example)
    if not examples:
        raise ValueError(f"{path}: no examples")
    return examples


def loader(examples, tokenizer, batch_size, *, shuffle, max_length):
    encoded = [encode_example(example, tokenizer, max_length) for example in examples]
    return DataLoader(encoded, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=partial(collate, pad_token_id=tokenizer.pad_token_id))


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def collect(model, data_loader, device):
    model.eval()
    rows, labels = [], []
    for batch in data_loader:
        batch = move(batch, device)
        logits = model(batch["input_ids"], batch["attention_mask"], batch["option_positions"],
                       batch["option_mask"], batch["question_types"])
        for row, count, label in zip(logits, batch["option_mask"].sum(-1), batch["labels"]):
            rows.append(row[:int(count)].float().cpu().tolist())
            labels.append(int(label))
    return rows, labels


def main():
    parser = argparse.ArgumentParser(description="Train Chun on a synthetic architecture exercise")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=DEFAULT_TRAIN_MAX_LENGTH)
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Optional directory for trained weights and calibration metadata")
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--calibration-jsonl", type=Path)
    parser.add_argument("--test-jsonl", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    paths = [args.train_jsonl, args.calibration_jsonl, args.test_jsonl]
    if any(path is not None for path in paths) and not all(path is not None for path in paths):
        parser.error("Provide all three JSONL splits together")

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    if all(path is not None for path in paths):
        train_examples, calibration_examples, test_examples = (read_jsonl(path) for path in paths)
        synthetic_training = False
    else:
        train_examples, calibration_examples, test_examples = make_splits()
        synthetic_training = True
    training = loader(train_examples, tokenizer, args.batch_size, shuffle=True, max_length=args.max_length)
    calibration = loader(calibration_examples, tokenizer, args.batch_size, shuffle=False, max_length=args.max_length)
    testing = loader(test_examples, tokenizer, args.batch_size, shuffle=False, max_length=args.max_length)
    model = Chun(args.checkpoint, freeze_backbone=not args.fine_tune).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 2e-5},
        {"params": list(model.question_type_embedding.parameters())
         + list(model.decision_transformer.parameters()) + list(model.scorer.parameters()), "lr": 1e-3},
    ])
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for raw_batch in training:
            batch = move(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"], batch["attention_mask"], batch["option_positions"],
                           batch["option_mask"], batch["question_types"])
            loss = decision_loss(logits, batch["labels"], batch["option_mask"], batch["question_types"])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        print({"epoch": epoch + 1, "mean_batch_loss": sum(losses) / len(losses)})

    calibration_logits, calibration_labels = collect(model, calibration, device)
    temperature = fit_temperature(calibration_logits, calibration_labels)
    test_logits, test_labels = collect(model, testing, device)
    raw = diagnostics([softmax(row) for row in test_logits], test_labels)
    calibrated = diagnostics([softmax(row, temperature) for row in test_logits], test_labels)
    print({"device": device, "temperature": temperature, "test_raw": raw, "test_calibrated": calibrated})
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.cpu().state_dict(), args.output_dir / "chun.pt")
        model.backbone.config.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        (args.output_dir / "metadata.json").write_text(json.dumps({
            "checkpoint": args.checkpoint, "temperature": temperature,
            "question_types": {"choice": 0, "score": 1, "noul": 2},
            "max_length": args.max_length,
            "architecture": asdict(DEFAULT_ARCHITECTURE),
            "synthetic_training_only": synthetic_training,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
