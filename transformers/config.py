from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    batch_size: int
    num_epochs: int
    lr: float
    seq_len: int
    d_model: int
    lang_src: str
    lang_tgt: str
    model_folder: str
    model_basename: str
    preload: Optional[str]
    tokenizer_file: str
    local_rank: int = -1
    global_rank: int = -1
    
def get_config() -> ModelConfig:
    return ModelConfig(
        batch_size=8,
        num_epochs=20,
        lr=1e-4,
        seq_len=350,
        d_model=512,
        lang_src="en",
        lang_tgt="it",
        model_folder="weights",
        model_basename="tmodel_",
        preload=None,
        tokenizer_file="tokenizer_{0}.json",
    )



def get_weights_file_path(config: ModelConfig, epoch: str) -> str:
    model_folder = config.model_folder
    model_basename = getattr(config, "model_basename", "tmodel_")
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path(".") / model_folder / model_filename)

def get_latest_weights_file_path(config: ModelConfig) -> str:
    model_folder = config.model_folder
    model_basename = config.model_basename
    # Check all files in the model folder
    model_files = Path(model_folder).glob(f"*.pt")
    # Sort by epoch number (ascending order)
    model_files = sorted(model_files, key=lambda x: int(x.stem.split('_')[-1]))
    if len(model_files) == 0:
        return None
    # Get the last one
    model_filename = model_files[-1]
    return str(model_filename)