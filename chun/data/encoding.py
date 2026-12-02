"""Reserve complete candidates before truncating state text."""

from .schema import DecisionExample, QUESTION_TYPES


def encode_example(example: DecisionExample, tokenizer, max_length: int = 512) -> dict:
    """Encode one decision and record each option's MASK position."""
    mask_id = tokenizer.mask_token_id
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    if None in (mask_id, cls_id, sep_id, pad_id):
        raise ValueError("Tokenizer needs MASK, CLS, SEP, and PAD IDs")
    if max_length < 1:
        raise ValueError("max_length must be positive")
    reserved = {mask_id, cls_id, sep_id, pad_id}

    def tokens(text: str) -> list[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if any(token_id in reserved for token_id in ids):
            raise ValueError("User text contains a reserved structural token")
        return ids

    prefix = tokens("State: ")
    state = tokens(example.state)
    question = tokens("\nQuestion: " + example.question)
    options_prefix = tokens("\nOptions:\n")
    option_tokens = [[mask_id] + tokens(" " + option) for option in example.options]
    fixed_length = 2 + len(prefix) + len(question) + len(options_prefix)
    fixed_length += sum(len(option) for option in option_tokens)
    state_budget = max_length - fixed_length
    if state_budget < 0:
        raise ValueError("Question and complete options exceed max_length")

    ids = [cls_id] + prefix + state[:state_budget] + question + options_prefix
    positions = []
    for option in option_tokens:
        positions.append(len(ids))
        ids.extend(option)
    ids.append(sep_id)
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "option_positions": positions,
        "question_type": QUESTION_TYPES[example.question_type],
        "label": example.label,
    }
