import argparse
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset
from tqdm import tqdm
import warnings
import wandb
import sacrebleu
import yaml
from tabulate import tabulate
import time

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from transformer.modelling.transformer import Transformer
from transformer.text.transformer_tokenizer import TokenizerTrainer
from transformer.dataset import TranslationDataset
from transformer.optimization import TransformerLRScheduler, build_optimizer

# Suppress warnings
warnings.filterwarnings("ignore")

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="transformer/configs/wmt17.yaml", help="Path to YAML config file")
    parser.add_argument("--resume_from", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--start_epoch", type=int, default=None, help="Epoch to start from (0-based index)")
    parser.add_argument("--epochs", type=int, default=None, help="Total number of epochs to train")
    args = parser.parse_args()

    # Load Config
    if not os.path.exists(args.config):
        # Fallback to try relative path if running from root
        potential_path = os.path.join(os.getcwd(), args.config)
        if os.path.exists(potential_path):
             args.config = potential_path
        else:
             print(f"Config file not found: {args.config}")
             return

    config = load_config(args.config)
    
    # Overrides
    if args.resume_from:
        config['resume_from'] = args.resume_from
    else:
        args.resume_from = config.get('resume_from', None)

    if args.start_epoch is not None:
        config['start_epoch'] = args.start_epoch
    else:
        args.start_epoch = config.get('start_epoch', 0)

    if args.epochs is not None:
        config['epochs'] = args.epochs

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    MIXED_PRECISION = config.get("mixed_precision", False) and (DEVICE == "cuda")

    # Extract Config
    PROJECT_NAME = config["project_name"]
    RUN_NAME = config["run_name"]
    BATCH_SIZE = config["batch_size"]
    EPOCHS = config["epochs"]
    LEARNING_RATE = config["learning_rate"]
    MAX_SEQ_LENGTH = config["max_seq_length"]
    VOCAB_SIZE = config["vocab_size"]
    D_MODEL = config["d_model"]
    N_HEADS = config["n_heads"]
    NUM_ENCODER_LAYERS = config["num_encoder_layers"]
    NUM_DECODER_LAYERS = config["num_decoder_layers"]
    DIM_FEEDFORWARD = config["dim_feedforward"]
    DROPOUT = config["dropout"]
    POSITIONAL_ENCODING_TYPE = config.get("positional_encoding_type", "sinusoidal")
    DATASET_NAME = config.get("dataset_name", "wmt17")
    DATASET_CONFIG = config.get("dataset_config", "de-en")
    WARMUP_STEPS = config.get("warmup_steps", 4000)
    USE_SCHEDULER = config.get("use_scheduler", False)


    # 1. Initialize WandB
    wandb.init(project=PROJECT_NAME, name=RUN_NAME, config=config)

    print("="*50)
    print(f"Run: {RUN_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Mixed Precision: {MIXED_PRECISION}")
    print(f"Dataset: {DATASET_NAME} ({DATASET_CONFIG})")
    
    if "data" in config:
        print(f"Dataset Version: {config['data'].get('dataset_version', 'N/A')}")
        print(f"Split Info: {config['data'].get('train_val_test_split', 'N/A')}")
    
    if "tokenizer" in config:
        print(f"Tokenizer: {config['tokenizer'].get('type', 'BPE')} (Vocab: {config['tokenizer'].get('vocab_size')})")
        print(f"Normalization: {config['tokenizer'].get('normalization', False)}")
    
    if "preprocessing" in config:
        print(f"Max Seq Length: {config['preprocessing'].get('max_seq_length')}")
        print(f"Min Seq Length: {config['preprocessing'].get('min_seq_length')}")
        print(f"Filter Long Sentences: {config['preprocessing'].get('filter_long_sentences')}")
    else:
        print(f"Max Seq Length: {MAX_SEQ_LENGTH} (Truncated)")
    
    print("="*50)

    # 2. Load Data (WMT17 de-en)
    # WMT17 is a large dataset. We will use a streaming approach or load a subset if it's too huge for disk space.
    # But since we have an H100 machine, let's try to load it. 
    # 'wmt14' is classic, 'wmt17' also exists. Huggingface dataset name is 'wmt17', subset 'de-en'.
    print(f"Loading {DATASET_NAME} dataset...")
    
    # Use workspace cache for large datasets
    WORKSPACE_DIR = "/data/cat/ws/tosa098h-transformer-ws"
    CACHE_DIR = os.path.join(WORKSPACE_DIR, "cache_huggingface")
    os.makedirs(CACHE_DIR, exist_ok=True)
    print(f"Using cache directory: {CACHE_DIR}")

    try:
        dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, trust_remote_code=True, cache_dir=CACHE_DIR)
    except Exception as e:
        print(f"Error loading {DATASET_NAME}: {e}")
        return

    # WMT17 is huge (millions). User requested the FULL dataset.
    # WMT17 'de-en' has train, validation, and test splits.
    train_data = dataset['train']
    
    if 'validation' in dataset:
        val_data = dataset['validation']
    else:
        # Fallback if no validation split
        print("No validation split found, splitting train...")
        split = train_data.train_test_split(test_size=config.get("val_split_size", 0.01), seed=42)
        train_data = split['train']
        val_data = split['test']
    
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")

    # 3. Train Tokenizer
    # For WMT, we should train a robust BPE.
    print("Preparing tokenizer...")
    trainer = TokenizerTrainer(vocab_size=VOCAB_SIZE)
    
    # Define an iterator that yields texts from the dataset
    def corpus_iterator():
        # Iterate in chunks to avoid loading everything into RAM if possible
        batch_size = 10000
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i : i + batch_size]
            for translation in batch["translation"]:
                yield translation["de"] # Source
                yield translation["en"] # Target

    # Save tokenizer to a specific WMT path
    tokenizer_path = os.path.join(os.path.dirname(__file__), "../../tokenizer_data_wmt17")
    tokenizer = trainer.train_and_get_tokenizer(corpus_iterator(), save_path=tokenizer_path)
    
    # 4. Create Datasets and Dataloaders
    print("Creating datasets...")
    def process_data(data):
        # Data is already in memory or accessible via HF dataset object
        # We need to extract the raw strings for our custom Dataset class
        # Ideally, our Dataset class should handle HF dataset objects directly to save memory.
        # But our TranslationDataset expects a list of tuples.
        # For 1M examples, a list of tuples is fine ~ 200MB RAM.
        raw_list = []
        for item in data: # Iterating HF dataset
            trans = item['translation']
            raw_list.append((trans['de'], trans['en'])) # Source: DE, Target: EN
        return raw_list

    # Note: process_data iterates the whole dataset. This might take a moment.
    train_ds = TranslationDataset(process_data(train_data), tokenizer, max_seq_length=MAX_SEQ_LENGTH)
    val_raw_list = process_data(val_data)
    val_ds = TranslationDataset(val_raw_list, tokenizer, max_seq_length=MAX_SEQ_LENGTH)

    # Subset for fast BLEU validation (e.g. 100 samples)
    val_bleu_subset = val_raw_list[:100]

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)

    # 5. Initialize Model
    print("Initializing model...")
    model = Transformer(
        vocab_size=len(tokenizer),
        d_model=D_MODEL,
        n_heads=N_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        max_len=MAX_SEQ_LENGTH,
        positional_encoding_type=POSITIONAL_ENCODING_TYPE
    )
    model.to(DEVICE)

    if args.resume_from:
        print(f"Resuming from checkpoint: {args.resume_from}")
        model.load_state_dict(torch.load(args.resume_from, map_location=DEVICE))
    
    n_params = count_parameters(model)
    print(f"Model Size: {n_params} parameters")
    wandb.log({"model_parameters": n_params})

    # 6. Optimizer and Loss
    if USE_SCHEDULER:
        print(f"Using TransformerLRScheduler with {WARMUP_STEPS} warmup steps.")
        # We start with lr=1.0 because the scheduler calculates the absolute LR value based on d_model
        # build_optimizer uses AdamW
        optimizer = build_optimizer(model, learning_rate=1.0, weight_decay=0.1) 
        scheduler = TransformerLRScheduler(optimizer, d_model=D_MODEL, warmup_steps=WARMUP_STEPS)
    else:
        print(f"Using Fixed Learning Rate: {LEARNING_RATE}")
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)
        scheduler = None

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)    
    # Determine Mixed Precision settings
    amp_dtype = torch.float16
    use_scaler = False
    
    if MIXED_PRECISION:
        if torch.cuda.is_bf16_supported():
            print("BFloat16 supported. Using BFloat16 (no scaler needed) for stability.")
            amp_dtype = torch.bfloat16
            use_scaler = False
        else:
            print("Using Float16 with GradScaler.")
            amp_dtype = torch.float16
            use_scaler = True

    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    # 7. Training Loop
    print("Starting training...")
    
    if "weights_dir" in config:
        weights_dir = config["weights_dir"]
    else:
        # Use workspace directory for checkpoints
        WORKSPACE_DIR = "/data/cat/ws/tosa098h-transformer-ws"
        weights_dir = os.path.join(WORKSPACE_DIR, "weights_wmt17")
    
    os.makedirs(weights_dir, exist_ok=True)
    
    # Also save tokenizer data there if needed, but weights are most important
    # For now ensuring weights are in the persistent workspace
    print(f"Saving checkpoints to {weights_dir}")

    global_step = args.start_epoch * len(train_loader)
    
    # Validation helper with return value
    def run_validation(current_epoch, step):
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation", leave=False):
                encoder_input = batch['encoder_input'].to(DEVICE)
                decoder_input = batch['decoder_input'].to(DEVICE)
                label = batch['label'].to(DEVICE)
                src_mask = batch['src_mask'].to(DEVICE)
                tgt_mask = batch['tgt_mask'].to(DEVICE)
                
                with torch.cuda.amp.autocast(enabled=MIXED_PRECISION, dtype=amp_dtype):
                    output = model(encoder_input, decoder_input, src_mask, tgt_mask)
                    output = output.view(-1, output.shape[-1])
                    label = label.view(-1)
                    loss = criterion(output, label)
                
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"Validation Loss: {avg_val_loss:.4f}")
        wandb.log({"val_loss": avg_val_loss, "epoch": current_epoch + 1}, step=step)
        model.train()
        return avg_val_loss
    
    # BLEU helper with return value
    def run_bleu_eval(step):
        # We assume val_bleu_subset is available in scope
        if not val_bleu_subset:
            return 0.0

        print(f"Running BLEU validation at step {step}...")
        model.eval()
        refs = []
        hyps = []
        
        for item in tqdm(val_bleu_subset, desc="BLEU Eval", leave=False):
            # item is tuple (src, tgt) from process_data
            src, tgt = item
            hyp = translate_single_sentence(src)
            refs.append(tgt)
            hyps.append(hyp)
        
        # sacrebleu expects refs as list of list of refs (column-wise)
        bleu = sacrebleu.corpus_bleu(hyps, [refs])
        
        print(f"BLEU Score: {bleu.score:.2f}")
        wandb.log({"bleu_score": bleu.score}, step=step)
        model.train()
        return bleu.score
    
    def translate_single_sentence(text, max_len=100):
        model.eval()
        src_ids = tokenizer.encode(text, add_special_tokens=False)
        src_ids = [tokenizer.bos_token_id] + src_ids + [tokenizer.eos_token_id]
        src_tensor = torch.tensor(src_ids).unsqueeze(0).to(DEVICE)
        src_mask = (src_tensor != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2) 
        
        with torch.no_grad():
            memory = model.encode(src_tensor, src_mask)
        
        ys = torch.ones(1, 1).fill_(tokenizer.bos_token_id).type(torch.long).to(DEVICE)
        
        for i in range(max_len - 1):
            sz = ys.size(1)
            tgt_mask = torch.triu(torch.ones(sz, sz, device=DEVICE)).transpose(0, 1).type(torch.bool)
            tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)
            
            with torch.no_grad():
                out = model.decode(ys, memory, src_mask=src_mask, tgt_mask=tgt_mask)
                logits = model.projection(out[:, -1])
            
            next_word = logits.argmax(dim=1).item()
            if next_word == tokenizer.eos_token_id:
                break
            ys = torch.cat([ys, torch.ones(1, 1).to(DEVICE).fill_(next_word).long()], dim=1)
        
        tokens = ys[0, 1:].tolist()
        return tokenizer.decode(tokens)

    def run_bleu_eval(step):
        # We assume val_bleu_subset is available in scope
        if not val_bleu_subset:
            return 0.0

        print(f"Running BLEU validation at step {step}...")
        model.eval()
        refs = []
        hyps = []
        
        for item in tqdm(val_bleu_subset, desc="BLEU Eval", leave=False):
            # item is tuple (src, tgt) from process_data
            src, tgt = item
            hyp = translate_single_sentence(src)
            refs.append(tgt)
            hyps.append(hyp)
        
        # sacrebleu expects refs as list of list of refs (column-wise)
        bleu = sacrebleu.corpus_bleu(hyps, [refs])
        
        print(f"BLEU Score: {bleu.score:.2f}")
        wandb.log({"bleu_score": bleu.score}, step=step)
        model.train()
        return bleu.score
    
    # Tracking variables
    best_val_loss = float('inf')
    best_bleu_score = 0.0
    start_time = time.time()
    
    for epoch in range(args.start_epoch, EPOCHS):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch in progress_bar:
            encoder_input = batch['encoder_input'].to(DEVICE)
            decoder_input = batch['decoder_input'].to(DEVICE)
            label = batch['label'].to(DEVICE)
            src_mask = batch['src_mask'].to(DEVICE)
            tgt_mask = batch['tgt_mask'].to(DEVICE)

            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=MIXED_PRECISION, dtype=amp_dtype):
                output = model(encoder_input, decoder_input, src_mask, tgt_mask)
                output = output.view(-1, output.shape[-1])
                label = label.view(-1)
                loss = criterion(output, label)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            if scheduler:
                scheduler.step()

            # Logging
            loss_val = loss.item()
            total_loss += loss_val
            
            current_lr = scheduler.get_last_lr()[0] if scheduler else LEARNING_RATE
            
            progress_bar.set_postfix(loss=loss_val, lr=current_lr)
            wandb.log({"train_loss": loss_val, "epoch": epoch + 1, "lr": current_lr}, step=global_step)
            global_step += 1

            # Validate every 5k steps
            if global_step > 0 and global_step % 5000 == 0:
                v_loss = run_validation(epoch, global_step)
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    save_path = os.path.join(weights_dir, "wmt17_best_val_loss.pt")
                    torch.save(model.state_dict(), save_path)
                    print(f"Saved best validation loss checkpoint to {save_path}")
            
            # BLEU Validation every 20k steps
            if global_step > 0 and global_step % 20000 == 0:
                bleu = run_bleu_eval(global_step)
                if bleu > best_bleu_score:
                    best_bleu_score = bleu
                    save_path = os.path.join(weights_dir, "wmt17_best_bleu.pt")
                    torch.save(model.state_dict(), save_path)
                    print(f"Saved best BLEU score checkpoint to {save_path}")

            # Save checkpoint every 50k steps
            if global_step > 0 and global_step % 50000 == 0:
                save_path = os.path.join(weights_dir, f"wmt17_step_{global_step}.pt")
                torch.save(model.state_dict(), save_path)
                print(f"Saved checkpoint to {save_path}")

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Training Loss: {avg_loss:.4f}")
        wandb.log({"epoch_train_loss": avg_loss, "epoch": epoch + 1})
        
        # Validation at end of epoch
        v_loss = run_validation(epoch, global_step)
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            save_path = os.path.join(weights_dir, "wmt17_best_val_loss.pt")
            torch.save(model.state_dict(), save_path)
            print(f"Saved best validation loss checkpoint to {save_path}")
        
        # Save checkpoint
        save_path = os.path.join(weights_dir, f"wmt17_epoch_{epoch+1}.pt")
        torch.save(model.state_dict(), save_path)
        print(f"Saved checkpoint to {save_path}")

    # End of Training Summary
    total_time = time.time() - start_time
    total_time_str = f"{int(total_time // 3600)}h {int((total_time % 3600) // 60)}m {int(total_time % 60)}s"
    
    # Final BLEU Check
    final_bleu = run_bleu_eval(global_step)
    if final_bleu > best_bleu_score:
        best_bleu_score = final_bleu
        save_path = os.path.join(weights_dir, "wmt17_best_bleu.pt")
        torch.save(model.state_dict(), save_path)
        print(f"Saved best BLEU score checkpoint to {save_path}")

    summary_data = [
        ["Total Training Time", total_time_str],
        ["Best Validation Loss", f"{best_val_loss:.4f}"],
        ["Best BLEU Score", f"{best_bleu_score:.2f}"],
        ["Final Training Loss", f"{avg_loss:.4f}"], # avg_loss from last epoch
        ["Global Steps", str(global_step)]
    ]

    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    print(tabulate(summary_data, headers=["Metric", "Value"], tablefmt="pretty"))
    print("="*50)
    
    # Log Summary to WandB as a custom Table
    tbl = wandb.Table(data=summary_data, columns=["Metric", "Value"])
    wandb.log({"training_summary": tbl})

    wandb.finish()

if __name__ == "__main__":
    main()
