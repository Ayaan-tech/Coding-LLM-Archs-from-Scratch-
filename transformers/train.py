import warnings
from pathlib import Path
import os
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from torch.distributed import init_process_group, destroy_process_group
import argparse
import wandb
import torchmetrics
import torch
import torch.nn as nn
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

try:
    from .config import get_config, get_weights_file_path, get_latest_weights_file_path 
    from .dataset import BilingualDataset, causal_mask
    from .model import build_transformer
except ImportError:
    from config import get_config, get_weights_file_path
    from dataset import BilingualDataset, causal_mask
    from model import build_transformer
    
def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_target,max_len,device):
    sos_idx = tokenizer_target.token_to_id('[SOS]')
    eos_idx = tokenizer_target.token_to_id('[EOS]')
    #Precompute the encoder output and reuse it for every token we get from the decoder
    encoder_output = model.encode(source, source_mask)
    # Initialize the decoder input with the sos token
    decoder_input = torch.empty(1,1).fill_(sos_idx).type_as(source).to(device)
    while True:
        if decoder_input.size(1) == max_len:
            break
        # Build mask for the target (decoder input)
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        # Calculate the output of the decoder
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        # Get the next token
        prob = model.project(out[:,-1])
        # Select the token with the max probability (because it is a greedy search)
        _, next_word = torch.max(prob, dim=-1)
        decoder_input = torch.cat([decoder_input, torch.empty(1,1).type_as(source).fill_(next_word.item()).to(device)], dim=1)
        if next_word == eos_idx:
            break
    return decoder_input.squeeze(0)
def run_validation(model ,validation_ds , tokenizer_src, tokenizer_target, max_len , device,print_msg, global_state,writer, num_examples=2):
    model.eval()
    count = 0
    source_texts = []
    expected=[]
    predicted= []
    # Size of control window
    console_width  =60
    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            assert encoder_input.size(0) == 1 , "Batch size must be 1 for validation"
            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_target, max_len, device)
            source_text = batch['src_text'][0]
            target_text = batch['tgt_text'][0]
            model_out_text = tokenizer_target.decode(model_out.detach().cpu().numpy())
            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)
            # Print to the console
            print_msg('-'*console_width)
            print_msg(f'SOURCE: {source_text}')
            print_msg(f'Target: {target_text}')
            print_msg(f'PREDICTED: {model_out_text}')
            if count == num_examples:
                break
    #Evaluate the character error rate 
    # computing the chaar error rate 
    metric = torchmetrics.CharErrorRate()
    cer = metric(predicted, expected)
    wandb.log({'valdation/cer': cer, 'global_step':global_state})
    #Compute the word error rate 
    metric_errorWords = torchmetrics.WordErrorRate()
    wer = metric_errorWords(predicted, expected)
    wandb.log({'valdation/wer': wer, 'global_step':global_state})
    #Computing the BLEU metric
    metric_bleu = torchmetrics.BLEUScore()
    bleu_score = metric_bleu(predicted, expected)
    wandb.log({'valdation/BLEU': bleu_score, 'global_step':global_state})
    
    
                
    
def get_all_sentences(ds, lang):
    for item in ds:
        yield item["translation"][lang]


def get_or_build_tokenizer(config, ds, language):
    tokenizer_path = Path(config["tokenizer_file"].format(language))
        
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)

    if not tokenizer_path.exists():
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds, language), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer


def get_ds(config):
    dataset_name_candidates = [
        "Helsinki-NLP/opus_books",
        "opus_books",
    ]
    last_error = None
    for dataset_name in dataset_name_candidates:
        try:
            ds_raw = load_dataset(dataset_name, f'{config["lang_src"]}-{config["lang_tgt"]}', split="train")
            break
        except Exception as exc:
            last_error = exc
            ds_raw = None
    if ds_raw is None:
        raise RuntimeError(
            "Unable to load the opus_books dataset from Hugging Face. "
            "Try setting HF_TOKEN or check network access."
        ) from last_error
    print(f"GPU {config.local_rank} - Loading tokenizers...")

    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config["lang_src"])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config["lang_tgt"])

    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size
    train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size], generator=torch.Generator().manual_seed(42))

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, config["lang_src"], config["lang_tgt"], config["seq_len"])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt, config["lang_src"], config["lang_tgt"], config["seq_len"])

    max_len_src = 0
    max_len_tgt = 0
    for item in ds_raw:
        src_ids = tokenizer_src.encode(item["translation"][config["lang_src"]]).ids
        tgt_ids = tokenizer_tgt.encode(item["translation"][config["lang_tgt"]]).ids
        max_len_src = max(max_len_src, len(src_ids))
        max_len_tgt = max(max_len_tgt, len(tgt_ids))

    print(f'GPU {config.local_rank} - Max length of source sentence: {max_len_src}')
    print(f'GPU {config.local_rank} - Max length of target sentence: {max_len_tgt}')

    train_dataloader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=False, sampler=DistributedSampler(train_ds, shuffle=True))
    # Validation uses greedy decoding and expects one example at a time.
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)
    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt


def get_model(config, vocab_src_len, vocab_tgt_len):
    return build_transformer(vocab_src_len, vocab_tgt_len, config["seq_len"], config["seq_len"], config["d_model"])


def train_model(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GPU {config.local_rank} - Using device: {device}")

    Path(config["model_folder"]).mkdir(parents=True, exist_ok=True)
    experiment_name = config.get("experiment_name", config.get("expirement_name", "runs/tmodel"))
    Path(experiment_name).mkdir(parents=True, exist_ok=True)
    print(f"GPU {config.local_rank} - Loading dataset...")
    train_dataloader, val_dataloader, tokenizer_src, tokenizer_target = get_ds(config)
    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_target.get_vocab_size()).to(device=device)

    writer = SummaryWriter(experiment_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], eps=1e-9)

    initial_epoch = 0
    global_step = 0
    wandb_run_id = 0

    if config["preload"] != ' ':
        if config.preload == 'latest':
            model_filename = get_latest_weights_file_path(config)
        else:
            model_filename = get_weights_file_path(config, int(config.preload))

        model_filename = get_weights_file_path(config, config["preload"])
        if model_filename is not None:
            print(f"Preloading model {model_filename}")
            state = torch.load(model_filename, map_location=device)
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            initial_epoch = state["epoch"] + 1
            global_step = state.get("global_step", 0)
            wandb_run_id = state['wandb_run_id']
            del state
        else:
            print(f'GPU {config.local_rank} - Could not find model to preload: {config.preload}. Starting from scratch')
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_target.token_to_id("[PAD]"), label_smoothing=0.1).to(device)

    for epoch in range(initial_epoch, config["num_epochs"]):
        train_loss_total = 0.0
        train_batches = 0
        batch_iterator = tqdm(train_dataloader, desc=f"Training epoch {epoch:02d}")

        for batch in batch_iterator:
            model.train()
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            label = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)

            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            proj_output = model.project(decoder_output)

            loss = loss_fn(proj_output.view(-1, tokenizer_target.get_vocab_size()), label.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_value = loss.item()
            train_loss_total += loss_value
            train_batches += 1
            writer.add_scalar("loss/train", loss_value, global_step)
            batch_iterator.set_postfix(loss=f"{loss_value:6.3f}")
            run_validation(model, val_dataloader, tokenizer_src,tokenizer_target, config['seq_len'], device, lambda msg: batch_iterator.write(msg), global_step,writer)
            global_step += 1

        model.eval()
        val_loss_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_dataloader:
                encoder_input = batch["encoder_input"].to(device)
                decoder_input = batch["decoder_input"].to(device)
                encoder_mask = batch["encoder_mask"].to(device)
                decoder_mask = batch["decoder_mask"].to(device)
                label = batch["label"].to(device)

                encoder_output = model.encode(encoder_input, encoder_mask)
                decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
                proj_output = model.project(decoder_output)
                loss = loss_fn(proj_output.view(-1, tokenizer_target.get_vocab_size()), label.view(-1))
                val_loss_total += loss.item()
                val_batches += 1

        avg_train_loss = train_loss_total / max(train_batches, 1)
        avg_val_loss = val_loss_total / max(val_batches, 1)
        writer.add_scalar("loss/epoch_train", avg_train_loss, epoch)
        writer.add_scalar("loss/epoch_val", avg_val_loss, epoch)
        print(f"Epoch {epoch:02d}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")

        model_filename = get_weights_file_path(config, f"{epoch:02d}")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "config": config,
            },
            model_filename,
        )

    writer.close()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    config = get_config()
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=config.batch_size)
    parser.add_argument('--num_epochs', type=int, default=config.num_epochs)
    parser.add_argument('--lr', type=float, default=config.lr)
    parser.add_argument('--seq_len', type=int, default=config.seq_len)
    parser.add_argument('--d_model', type=int, default=config.d_model)
    parser.add_argument('--lang_src', type=str, default=config.lang_src)
    parser.add_argument('--lang_tgt', type=str, default=config.lang_tgt)
    parser.add_argument('--model_folder', type=str, default=config.model_folder)
    parser.add_argument('--model_basename', type=str, default=config.model_basename)
    parser.add_argument('--preload', type=str, default=config.preload)
    parser.add_argument('--tokenizer_file', type=str, default=config.tokenizer_file)
    parser.add_argument('--wandb_group', type=str, default="exp1")
    args = parser.parse_args()
    
    config.__dict__.update(vars(args))
    # Add local rank and global rank to the config
    config.local_rank = int(os.environ['LOCAL_RANK'])
    config.global_rank = int(os.environ['RANK'])
    assert config.local_rank != -1 , "LOCAL_RANK environment variable not set"
    assert config.global_rank != -1, "RANK environment variable not set"
    if config.local_rank == 0:
        print('Configuration..')
        for key, value in config.__dict__.items():
            print(f"{key:>20}: {value}")
    init_process_group(backend='nccl')
    torch.cuda.set_device(config.local_rank)
    
    train_model(config)
    # Destroy process group 
    
    destroy_process_group()
    
