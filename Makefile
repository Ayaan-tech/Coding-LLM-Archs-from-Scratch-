SHELL := /bin/bash

COMPOSE ?= docker compose
SERVICE ?= trainer

NPROC ?= 2
GPUS ?= all

BATCH_SIZE ?= 8
NUM_EPOCHS ?= 20
LR ?= 1e-4
SEQ_LEN ?= 350
D_MODEL ?= 512
LANG_SRC ?= en
LANG_TGT ?= it
MODEL_FOLDER ?= transformers/weights
TOKENIZER_FILE ?= transformers/tokenizer_{0}.json

.PHONY: help build train up down logs shell tensorboard train-local clean

help:
	@echo "Available targets:"
	@echo "  make build              Build production GPU image"
	@echo "  make train NPROC=2      Run distributed training in Docker"
	@echo "  make train-local        Run distributed training on host machine"
	@echo "  make tensorboard        Start TensorBoard on http://localhost:6006"
	@echo "  make shell              Open shell in trainer container"
	@echo "  make logs               Follow trainer logs"
	@echo "  make up                 Start trainer service"
	@echo "  make down               Stop and remove compose services"
	@echo "  make clean              Remove containers, images, and local caches"

build:
	$(COMPOSE) build --pull $(SERVICE)

train:
	NPROC_PER_NODE=$(NPROC) \
	BATCH_SIZE=$(BATCH_SIZE) NUM_EPOCHS=$(NUM_EPOCHS) LR=$(LR) \
	SEQ_LEN=$(SEQ_LEN) D_MODEL=$(D_MODEL) LANG_SRC=$(LANG_SRC) LANG_TGT=$(LANG_TGT) \
	MODEL_FOLDER=$(MODEL_FOLDER) TOKENIZER_FILE=$(TOKENIZER_FILE) \
	$(COMPOSE) run --rm $(SERVICE)

up:
	NPROC_PER_NODE=$(NPROC) $(COMPOSE) up -d $(SERVICE)

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f $(SERVICE)

shell:
	$(COMPOSE) run --rm --entrypoint bash $(SERVICE)

tensorboard:
	$(COMPOSE) up -d tensorboard

train-local:
	torchrun --standalone --nnodes=1 --nproc_per_node=$(NPROC) \
		-m transformers.train \
		--batch_size $(BATCH_SIZE) \
		--num_epochs $(NUM_EPOCHS) \
		--lr $(LR) \
		--seq_len $(SEQ_LEN) \
		--d_model $(D_MODEL) \
		--lang_src $(LANG_SRC) \
		--lang_tgt $(LANG_TGT) \
		--model_folder $(MODEL_FOLDER) \
		--tokenizer_file $(TOKENIZER_FILE)

clean:
	$(COMPOSE) down --rmi local --volumes --remove-orphans
	rm -rf .pytest_cache __pycache__ .mypy_cache