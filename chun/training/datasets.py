"""Labeled JSONL ingestion and dynamic-option batching."""

from functools import partial
import json
from pathlib import Path

from torch.utils.data import DataLoader

from ..data import DecisionExample, collate, encode_example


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
            raise ValueError(f"{path}:{line_number}: labeled rows require a label")
        examples.append(example)
    if not examples:
        raise ValueError(f"{path}: no examples")
    return examples


def make_loader(examples, tokenizer, batch_size, *, shuffle, max_length):
    encoded = [encode_example(example, tokenizer, max_length) for example in examples]
    return DataLoader(encoded, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=partial(collate, pad_token_id=tokenizer.pad_token_id))
