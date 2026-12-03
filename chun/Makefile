ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
VENV ?= $(ROOT)/.venv
PYTHON ?= $(VENV)/bin/python
SYSTEM_PYTHON ?= python3
TENSORBOARD ?= $(VENV)/bin/tensorboard
LOG_DIR ?= runs/chun
PORT ?= 6006
TRAIN_ARGS ?=
MODEL_DIR ?=
INPUT ?=

.PHONY: help setup test smoke train dashboard tensorboard smoke-trained predict

help:
	@echo "From the repository root: make -C chun <target>"
	@echo "make setup                          Create .venv and install Chun dependencies"
	@echo "make test                           Run Chun tests"
	@echo "make smoke                          Trace a real ModernBERT forward pass"
	@echo "make train TRAIN_ARGS='...'         Train and log to TensorBoard"
	@echo "make dashboard                      Open TensorBoard on port $(PORT)"
	@echo "make smoke-trained MODEL_DIR=...    Trace a saved trained model"
	@echo "make predict MODEL_DIR=... INPUT=... Predict from JSON"

$(VENV)/bin/python:
	$(SYSTEM_PYTHON) -m venv "$(VENV)"

setup: $(VENV)/bin/python
	$(PYTHON) -m pip install -r "$(ROOT)/chun/requirements.txt"

test:
	cd "$(ROOT)" && $(PYTHON) -B -m unittest discover -s chun/tests -v

smoke:
	cd "$(ROOT)" && $(PYTHON) -m chun.smoke_fp

train:
	cd "$(ROOT)" && $(PYTHON) -m chun.train --log-dir "$(LOG_DIR)" $(TRAIN_ARGS)

dashboard tensorboard:
	cd "$(ROOT)" && $(TENSORBOARD) --logdir "$(LOG_DIR)" --port "$(PORT)"

smoke-trained:
	@test -n "$(MODEL_DIR)" || (echo "Set MODEL_DIR to a saved artifact path"; exit 2)
	cd "$(ROOT)" && $(PYTHON) -m chun.smoke_fp --model-dir "$(MODEL_DIR)"

predict:
	@test -n "$(MODEL_DIR)" || (echo "Set MODEL_DIR to a saved artifact path"; exit 2)
	@test -n "$(INPUT)" || (echo "Set INPUT to a JSON request path"; exit 2)
	cd "$(ROOT)" && $(PYTHON) -m chun.predict --model-dir "$(MODEL_DIR)" --input "$(INPUT)"
