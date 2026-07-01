# Transformers Module

This folder contains the end-to-end transformer training stack used in this repository.

## What is inside

- `train.py`: distributed training entrypoint (PyTorch DDP + `torchrun`)
- `model.py`: transformer architecture components
- `dataset.py`: bilingual dataset preparation and masks
- `config.py`: dataclass-based training configuration
- `attention_visualizer.py`: utilities for attention inspection
- `tokenizer_en.json`, `tokenizer_it.json`: tokenizers for source/target languages
- `runs/`: TensorBoard logs
- `weights/`: saved checkpoints

## Distributed Training

The script expects `torchrun` to set:

- `LOCAL_RANK`
- `RANK`

Single-node multi-GPU example:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 -m transformers.train
```

## Typical Overrides

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 -m transformers.train \
  --batch_size 8 \
  --num_epochs 20 \
  --lr 1e-4 \
  --seq_len 350 \
  --d_model 512 \
  --lang_src en \
  --lang_tgt it \
  --model_folder transformers/weights \
  --tokenizer_file transformers/tokenizer_{0}.json
```

## Logging and Tracking

- TensorBoard logs are written to `transformers/runs`
- Checkpoints are written to `transformers/weights`
- Validation metrics can be tracked with Weights & Biases (`wandb`)

## Credits

- Learning implementation inspiration: Umar Jamil (YouTube)
- Research foundation: *Attention Is All You Need* (Vaswani et al., 2017)