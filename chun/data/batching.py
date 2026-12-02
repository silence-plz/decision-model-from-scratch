"""Pad input tokens and answer options on separate axes."""


def collate(examples: list[dict], pad_token_id: int) -> dict:
    import torch

    if not examples:
        raise ValueError("Cannot collate an empty batch")
    batch_size = len(examples)
    length = max(len(example["input_ids"]) for example in examples)
    count = max(len(example["option_positions"]) for example in examples)
    ids = torch.full((batch_size, length), pad_token_id, dtype=torch.long)
    attention = torch.zeros((batch_size, length), dtype=torch.long)
    positions = torch.zeros((batch_size, count), dtype=torch.long)
    option_mask = torch.zeros((batch_size, count), dtype=torch.bool)
    types = torch.empty(batch_size, dtype=torch.long)
    labels = torch.full((batch_size,), -100, dtype=torch.long)
    for row, example in enumerate(examples):
        n = len(example["input_ids"])
        k = len(example["option_positions"])
        ids[row, :n] = torch.tensor(example["input_ids"])
        attention[row, :n] = 1
        positions[row, :k] = torch.tensor(example["option_positions"])
        option_mask[row, :k] = True
        types[row] = example["question_type"]
        if example["label"] is not None:
            labels[row] = example["label"]
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "option_positions": positions,
        "option_mask": option_mask,
        "question_types": types,
        "labels": labels,
    }
