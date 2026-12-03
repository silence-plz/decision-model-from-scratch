"""Supervised Chun training with separate validation, calibration, and test roles."""

from dataclasses import asdict
import json
from time import perf_counter

import torch
from transformers import AutoTokenizer

from ..config import DEFAULT_ARCHITECTURE
from ..config.training import parse_training_args
from ..data import QUESTION_TYPES
from ..evaluation import diagnostics, fit_temperature, ranked_probability_score, softmax
from ..model import Chun
from .datasets import make_loader, read_jsonl
from .monitor import RunMonitor
from .objectives import decision_loss
from .synthetic import make_splits


def to_device(batch, device):
    return {name: tensor.to(device) for name, tensor in batch.items()}


def forward_batch(model, batch):
    return model(batch["input_ids"], batch["attention_mask"], batch["option_positions"],
                 batch["option_mask"], batch["question_types"])


def gradient_norm(module):
    """L2 norm across one component's gradients before clipping."""
    norms = [parameter.grad.detach().float().norm()
             for parameter in module.parameters() if parameter.grad is not None]
    if not norms:
        return 0.0
    return torch.stack(norms).norm()


@torch.no_grad()
def collect(model, data_loader, device):
    model.eval()
    rows, labels, types = [], [], []
    for raw_batch in data_loader:
        batch = to_device(raw_batch, device)
        logits = forward_batch(model, batch)
        for row, count, label, question_type in zip(
            logits, batch["option_mask"].sum(-1), batch["labels"], batch["question_types"]
        ):
            rows.append(row[:int(count)].float().cpu().tolist())
            labels.append(int(label))
            types.append(int(question_type))
    return rows, labels, types


def log_distribution_metrics(monitor, split, rows, labels, types, epoch, temperature=1.0):
    probabilities = [softmax(row, temperature) for row in rows]
    report = diagnostics(probabilities, labels)
    monitor.metrics(split, report, epoch)
    for name, type_id in QUESTION_TYPES.items():
        indices = [index for index, value in enumerate(types) if value == type_id]
        if not indices:
            continue
        subset = diagnostics([probabilities[index] for index in indices],
                             [labels[index] for index in indices])
        monitor.scalar(f"{split}/{name}_accuracy", subset["accuracy"], epoch)
        monitor.scalar(f"{split}/{name}_count", len(indices), epoch)
        if name == "score":
            rps = sum(ranked_probability_score(probabilities[index], labels[index])
                      for index in indices) / len(indices)
            monitor.scalar(f"{split}/score_rps", rps, epoch)
            report["score_rps"] = rps
    return report


def train_epoch(model, data_loader, optimizer, monitor, config, device, epoch, global_step):
    model.train()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    total_loss = correct = examples_seen = 0
    for batch_number, raw_batch in enumerate(data_loader, start=1):
        batch = to_device(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = forward_batch(model, batch)
        labels = batch["labels"]
        loss = decision_loss(logits, labels, batch["option_mask"], batch["question_types"],
                             rps_weight=config.rps_weight)
        loss.backward()
        should_log = (global_step + 1) % config.log_every == 0 or batch_number == len(data_loader)
        if should_log:
            component_gradients = {
                "type_embedding": gradient_norm(model.question_type_embedding),
                "decision_transformer": gradient_norm(model.decision_transformer),
                "scorer": gradient_norm(model.scorer),
                "backbone": gradient_norm(model.backbone) if config.fine_tune else 0.0,
            }
        grad_norm = torch.nn.utils.clip_grad_norm_(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            config.max_grad_norm, error_if_nonfinite=True,
        )
        optimizer.step()

        count = labels.numel()
        total_loss += float(loss.detach()) * count
        correct += int((logits.argmax(-1) == labels).sum())
        examples_seen += count
        global_step += 1
        if should_log:
            monitor.scalar("train/step_loss", loss.detach(), global_step)
            step_accuracy = (logits.argmax(-1) == labels).float().mean()
            monitor.scalar("train/step_accuracy", step_accuracy, global_step)
            monitor.scalar("train/gradient_norm_before_clip", grad_norm, global_step)
            for name, value in component_gradients.items():
                monitor.scalar(f"train/grad_{name}", value, global_step)
            monitor.scalar("optimizer/head_lr", optimizer.param_groups[1]["lr"], global_step)
            backbone_lr = optimizer.param_groups[0]["lr"] if config.fine_tune else 0
            monitor.scalar("optimizer/backbone_lr", backbone_lr, global_step)

    if device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - started
    train_report = {"loss": total_loss / examples_seen, "accuracy": correct / examples_seen,
                    "examples_per_second": examples_seen / seconds, "epoch_seconds": seconds}
    monitor.metrics("train", train_report, epoch)
    if device == "cuda":
        monitor.scalar("system/cuda_peak_allocated_mb", torch.cuda.max_memory_allocated() / 2**20, epoch)
    return global_step, train_report


def load_splits(config):
    if config.train_jsonl is None:
        return (*make_splits(config.seed), True)
    train = read_jsonl(config.train_jsonl)
    validation = read_jsonl(config.validation_jsonl) if config.validation_jsonl else None
    calibration = read_jsonl(config.calibration_jsonl)
    test = read_jsonl(config.test_jsonl)
    return train, validation, calibration, test, False


def save_artifact(directory, model, tokenizer, config, temperature, synthetic_training):
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), directory / "chun.pt")
    model.backbone.config.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    metadata = {
        "checkpoint": config.checkpoint,
        "temperature": temperature,
        "question_types": QUESTION_TYPES,
        "max_length": config.max_length,
        "architecture": asdict(DEFAULT_ARCHITECTURE),
        "synthetic_training_only": synthetic_training,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    config = parse_training_args()
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.checkpoint)
    train_rows, validation_rows, calibration_rows, test_rows, synthetic = load_splits(config)
    splits = {"train": train_rows, "calibration": calibration_rows, "test": test_rows}
    if validation_rows is not None:
        splits["validation"] = validation_rows
    loaders = {
        name: make_loader(rows, tokenizer, config.batch_size,
                          shuffle=(name == "train"), max_length=config.max_length)
        for name, rows in splits.items()
    }

    model = Chun(config.checkpoint, freeze_backbone=not config.fine_tune).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": config.backbone_lr},
        {"params": list(model.question_type_embedding.parameters())
         + list(model.decision_transformer.parameters()) + list(model.scorer.parameters()),
         "lr": config.head_lr},
    ])
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    split_sizes = {name: len(rows) for name, rows in splits.items()}
    monitor = RunMonitor(config, device=device, split_sizes=split_sizes,
                         trainable_parameters=trainable)
    print(f"TensorBoard run: {monitor.directory}")
    print(f"Device: {device}; trainable parameters: {trainable:,}")

    try:
        global_step = 0
        for epoch in range(1, config.epochs + 1):
            global_step, train_report = train_epoch(
                model, loaders["train"], optimizer, monitor, config, device, epoch, global_step
            )
            print({"epoch": epoch, "train": train_report})
            if "validation" in loaders:
                rows, labels, types = collect(model, loaders["validation"], device)
                report = log_distribution_metrics(monitor, "validation", rows, labels, types, epoch)
                print({"epoch": epoch, "validation": report})
            monitor.flush()

        calibration_logits, calibration_labels, calibration_types = collect(
            model, loaders["calibration"], device
        )
        temperature = fit_temperature(calibration_logits, calibration_labels)
        monitor.scalar("calibration/temperature", temperature, config.epochs)
        raw_calibration = log_distribution_metrics(
            monitor, "calibration_raw", calibration_logits, calibration_labels,
            calibration_types, config.epochs,
        )
        calibrated_calibration = log_distribution_metrics(
            monitor, "calibration_calibrated", calibration_logits, calibration_labels,
            calibration_types, config.epochs, temperature,
        )
        test_logits, test_labels, test_types = collect(model, loaders["test"], device)
        raw_test = log_distribution_metrics(monitor, "test_raw", test_logits, test_labels,
                                            test_types, config.epochs)
        calibrated_test = log_distribution_metrics(monitor, "test_calibrated", test_logits,
                                                   test_labels, test_types, config.epochs, temperature)
        print({"temperature": temperature, "calibration_raw": raw_calibration,
               "calibration_calibrated": calibrated_calibration,
               "test_raw": raw_test, "test_calibrated": calibrated_test})
        monitor.flush()
        artifact_dir = config.output_dir or monitor.directory / "artifact"
        save_artifact(artifact_dir, model, tokenizer, config, temperature, synthetic)
        print(f"Saved inference artifact: {artifact_dir}")
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
