## LLM Fundamentals

This repository is my hands-on lab to learn LLM fundamentals, implement ideas from research papers, and continuously improve experiments as I study new techniques.

## Current Focus

- Transformer-based sequence-to-sequence training (English -> Italian)
- Distributed data-parallel training on multiple GPUs
- Reproducible containerized workflows for production-style runs

## Credits and Acknowledgements

- Credit: Umar Jamil (YouTube channel) for practical deep learning and transformer implementation guidance.
- Acknowledgement: *Attention Is All You Need* (Vaswani et al., 2017), the foundational paper behind this implementation direction.

## Repository Layout

- `transformers/`: model, dataset, training loop, tokenizers, experiment outputs
- `docker-compose.yml`: GPU-enabled distributed training services
- `Makefile`: one-command build/run/dev workflows
- `pyproject.toml`: project metadata and Python dependencies

## Quick Start

### 1) Local environment

```bash
uv sync
```

### 2) Train on local GPUs (distributed)

```bash
make train-local NPROC=2
```

### 3) Build production image

```bash
make build
```

### 4) Train in Docker with GPUs

```bash
make train NPROC=2
```

### 5) Start TensorBoard

```bash
make tensorboard
```

Open: `http://localhost:6006`

## Notes

- Set `WANDB_API_KEY` in `.env` if using Weights & Biases logging.
- Set `HF_TOKEN` in `.env` if your dataset download needs authentication.
- Weights and logs are persisted under `transformers/weights` and `transformers/runs`.
