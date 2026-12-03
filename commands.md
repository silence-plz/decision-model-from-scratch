# Chun commands

Run these commands from the repository root with `make -C chun`. The [Makefile](chun/Makefile) creates `.venv` in the repository root and installs PyTorch, Transformers, and TensorBoard. The dashboard uses **TensorBoard** with PyTorch; the TensorFlow package is not required. [PyTorch documents `SummaryWriter`](https://docs.pytorch.org/docs/stable/tensorboard.html) for this integration.

## Start

```sh
make -C chun setup
make -C chun test
make -C chun smoke
```

`make -C chun smoke` downloads the pretrained ModernBERT checkpoint on its first run and traces one forward pass. Its decision layers have random weights until trained.

## Train and monitor

In one terminal:

```sh
make -C chun train
```

In another terminal:

```sh
make -C chun dashboard
```

Open <http://localhost:6006/>. Each training run gets a unique directory under `runs/chun/`, containing TensorBoard events, `config.json`, and an `artifact/` folder with trained weights, tokenizer, backbone config, and fitted temperature. The training command prints both paths.

The dashboard records step loss, step accuracy, gradient norm before clipping, learning rates, epoch loss and accuracy, examples per second, epoch duration, and CUDA peak allocated memory when CUDA is used. With a validation split, it also records validation accuracy, NLL, Brier loss, ECE, per-question-type accuracy, and Score RPS each epoch. Calibration and test metrics appear only after training. The test split is evaluated once.

## Train on labeled data

Use separate JSONL files for training, validation, calibration, and test. Every line needs `state`, `question`, `options`, `question_type`, and a local integer `label`:

```json
{"state":"Red Nike shoes","question":"What is the brand?","options":["Adidas","Nike","Other"],"question_type":"choice","label":1}
```

```sh
make -C chun train TRAIN_ARGS='--train-jsonl data/train.jsonl --validation-jsonl data/validation.jsonl --calibration-jsonl data/calibration.jsonl --test-jsonl data/test.jsonl --fine-tune --epochs 5'
```

`--validation-jsonl` is optional, but without it the dashboard has no held-out curve during training. Keep related items in one split. The calibration split fits the output temperature after training; the test split measures the final result. Run `make -C chun help` to see the short target list, or `.venv/bin/python -m chun.train --help` for all training flags.

## Use a trained artifact

Replace the example path with the `artifact/` path printed by the training command:

```sh
make -C chun smoke-trained MODEL_DIR=/path/to/artifact
make -C chun predict MODEL_DIR=/path/to/artifact INPUT=request.json
```

`request.json` has the same fields as a training row except `label`. It may contain one object or an array of objects. The outputs are probabilities over the supplied options, not a calibration guarantee; inspect held-out metrics before using them for decisions.

## Useful overrides

```sh
make -C chun train LOG_DIR=/tmp/chun-runs TRAIN_ARGS='--run-name experiment-a --batch-size 4 --log-every 5'
make -C chun dashboard LOG_DIR=/tmp/chun-runs PORT=6007
make -C chun test PYTHON=/path/to/python
```

See [chun/README.md](chun/README.md) for the architecture and Python inference API.
