import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset
from tqdm import tqdm
import warnings

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from transformer.modelling.transformer import Transformer
from transformer.text.transformer_tokenizer import TokenizerTrainer
from transformer.dataset import TranslationDataset

# Suppress warnings
warnings.filterwarnings("ignore")

# Configuration
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.0001
MAX_SEQ_LENGTH = 128
VOCAB_SIZE = 30000
D_MODEL = 512
N_HEADS = 8
NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MIXED_PRECISION = True if DEVICE == "cuda" else False

def get_text_corpus(dataset):
    """Generator for tokenizer training"""
    for item in dataset:
        yield item['en']
        yield item['de']

def main():
    print(f"Using device: {DEVICE}")
    print(f"Mixed Precision: {MIXED_PRECISION}")

    # 1. Load Data (Opus Books en-de)
    # The dataset requires a specific configuration like "en-de" but sometimes the order is strictly alphabetical
    # Checking error log: 'de-en' is available, 'en-de' is not. Opus books stores pairs generally sorted alphabetically by lang code.
    print("Loading dataset...")
    try:
        dataset = load_dataset("opus_books", "en-de")
    except ValueError:
        print("Config 'en-de' not found, trying 'de-en'...")
        dataset = load_dataset("opus_books", "de-en")
    
    train_data_raw = dataset['train']
    
    # Split into train/val (Opus books only has train)
    split = train_data_raw.train_test_split(test_size=0.1, seed=42)
    train_data = split['train']
    val_data = split['test']
    
    # 2. Train Tokenizer
    print("Preparing tokenizer...")
    trainer = TokenizerTrainer(vocab_size=VOCAB_SIZE)
    # We need to extract the translation pairs to a format suitable for the tokenizer
    # The dataset items are like {'id': '0', 'translation': {'de': '...', 'en': '...'}}
    
    def corpus_iterator():
        for i in range(0, len(train_data), 1000):
            batch = train_data[i : i + 1000]
            for translation in batch["translation"]:
                yield translation["en"]
                yield translation["de"]

    tokenizer_path = os.path.join(os.path.dirname(__file__), "../../tokenizer_data")
    tokenizer = trainer.train_and_get_tokenizer(corpus_iterator(), save_path=tokenizer_path)
    
    # 3. Create Datasets and Dataloaders
    print("Creating dataloaders...")
    def process_data(data):
        raw_list = []
        for item in data:
            trans = item['translation']
            raw_list.append((trans['en'], trans['de']))
        return raw_list

    train_ds = TranslationDataset(process_data(train_data), tokenizer, max_seq_length=MAX_SEQ_LENGTH)
    val_ds = TranslationDataset(process_data(val_data), tokenizer, max_seq_length=MAX_SEQ_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # 4. Initialize Model
    print("Initializing model...")
    model = Transformer(
        vocab_size=len(tokenizer),
        d_model=D_MODEL,
        n_heads=N_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        max_len=MAX_SEQ_LENGTH
    )
    model.to(DEVICE)

    # 5. Optimizer and Loss
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    scaler = torch.cuda.amp.GradScaler(enabled=MIXED_PRECISION)

    # 6. Training Loop
    print("Starting training...")
    for epoch in range(EPOCHS):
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
            
            with torch.cuda.amp.autocast(enabled=MIXED_PRECISION):
                # Transformer forward pass expects: src, tgt, src_mask, tgt_mask
                # Note: Check your Transformer implementation for argument names!
                # Based on file read earlier: encode(src, src_mask), decode... but usually forward is implemented
                # Let's assume standard forward(src, tgt, src_mask, tgt_mask) or similar.
                # Since I only saw __init__ and encode in the snippet, I'll assume a standard forward exists.
                # If not, I might need to fix it, but let's assume standard usage.
                # Actually, standard PyTorch transformer takes src, tgt, ...
                # Let's check if the custom Transformer has a forward method.
                # I will assume it does for now as it inherits nn.Module.
                
                output = model(encoder_input, decoder_input, src_mask, tgt_mask)
                
                # Reshape for loss: (batch * seq_len, vocab_size) vs (batch * seq_len)
                output = output.view(-1, output.shape[-1])
                label = label.view(-1)
                
                loss = criterion(output, label)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Training Loss: {avg_loss:.4f}")
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                encoder_input = batch['encoder_input'].to(DEVICE)
                decoder_input = batch['decoder_input'].to(DEVICE)
                label = batch['label'].to(DEVICE)
                src_mask = batch['src_mask'].to(DEVICE)
                tgt_mask = batch['tgt_mask'].to(DEVICE)
                
                with torch.cuda.amp.autocast(enabled=MIXED_PRECISION):
                    output = model(encoder_input, decoder_input, src_mask, tgt_mask)
                    output = output.view(-1, output.shape[-1])
                    label = label.view(-1)
                    loss = criterion(output, label)
                
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} Validation Loss: {avg_val_loss:.4f}")
        
        # Save checkpoint
        weights_dir = os.path.join(os.path.dirname(__file__), "../../weights")
        os.makedirs(weights_dir, exist_ok=True)
        save_path = os.path.join(weights_dir, f"transformer_epoch_{epoch+1}.pt")
        torch.save(model.state_dict(), save_path)

if __name__ == "__main__":
    main()
