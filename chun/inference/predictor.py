"""Load a trained Chun artifact and run typed, variable-option inference."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from ..data import DecisionExample, collate, encode_example
from ..model import Chun


class ChunPredictor:
    def __init__(self, model: Chun, tokenizer, *, temperature: float = 1.0,
                 max_length: int = 512, device: str | None = None):
        if temperature <= 0 or max_length < 1:
            raise ValueError("Temperature and max_length must be positive")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.max_length = max_length

    @classmethod
    def from_artifact(cls, directory: str | Path, *, device: str | None = None):
        """Load local config/tokenizer/weights saved by `python -m chun.train`."""
        directory = Path(directory)
        metadata = json.loads((directory / "metadata.json").read_text())
        config = AutoConfig.from_pretrained(directory, local_files_only=True)
        backbone = AutoModel.from_config(config)
        architecture = metadata["architecture"]
        model = Chun(metadata["checkpoint"], backbone=backbone, **architecture)
        weights = torch.load(directory / "chun.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        return cls(model, tokenizer, temperature=metadata["temperature"],
                   max_length=metadata["max_length"], device=device)

    @torch.inference_mode()
    def predict(self, examples: list[DecisionExample], *, batch_size: int = 8) -> list[dict]:
        if not examples:
            raise ValueError("Provide at least one decision example")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        answers = []
        for start in range(0, len(examples), batch_size):
            chunk = examples[start:start + batch_size]
            encoded = [encode_example(example, self.tokenizer, self.max_length) for example in chunk]
            batch = collate(encoded, self.tokenizer.pad_token_id)
            batch = {key: value.to(self.device) for key, value in batch.items()}
            probabilities = self.model.probabilities(batch, self.temperature).cpu()
            for example, row in zip(chunk, probabilities):
                values = row[:len(example.options)].tolist()
                winner = max(range(len(values)), key=values.__getitem__)
                answers.append({
                    "question_type": example.question_type,
                    "options": example.options,
                    "probabilities": values,
                    "predicted_index": winner,
                    "predicted_option": example.options[winner],
                })
        return answers


def main():
    parser = argparse.ArgumentParser(description="Run Chun inference on JSON requests")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSON object or array of decision requests")
    parser.add_argument("--device", help="Optional torch device, such as cpu or cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    examples = [DecisionExample(**item) for item in (raw if isinstance(raw, list) else [raw])]
    predictor = ChunPredictor.from_artifact(args.model_dir, device=args.device)
    result = predictor.predict(examples, batch_size=args.batch_size)
    print(json.dumps(result if isinstance(raw, list) else result[0], indent=2))


if __name__ == "__main__":
    main()
