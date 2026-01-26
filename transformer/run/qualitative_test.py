import sys
import os
import torch
import argparse
import yaml
from transformers import GPT2Tokenizer
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from transformer.modelling.transformer import Transformer

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_model_and_tokenizer(config, checkpoint_path, device):
    # Load Tokenizer
    tokenizer_path = os.path.join(os.path.dirname(__file__), "../../tokenizer_data_wmt17")
    vocab_file = os.path.join(tokenizer_path, "vocab.json")
    merges_file = os.path.join(tokenizer_path, "merges.txt")
    
    if not os.path.exists(vocab_file):
        raise FileNotFoundError(f"Tokenizer data not found at {tokenizer_path}")

    tokenizer = GPT2Tokenizer(vocab_file=vocab_file, merges_file=merges_file)
    tokenizer.add_special_tokens({
        "pad_token": "[PAD]",
        "bos_token": "[BOS]",
        "eos_token": "[EOS]",
        "unk_token": "[UNK]"
    })
    
    # Model Params from Config
    model = Transformer(
        vocab_size=len(tokenizer),
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        num_encoder_layers=config["num_encoder_layers"],
        num_decoder_layers=config["num_decoder_layers"],
        dim_feedforward=config["dim_feedforward"],
        dropout=config["dropout"],
        max_len=config.get("max_seq_length", 100)
    )
    
    print(f"Loading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    return model, tokenizer

def translate(model, tokenizer, text, device, max_len=100):
    model.eval()
    
    # Encode Input
    src_ids = tokenizer.encode(text, add_special_tokens=False)
    src_ids = [tokenizer.bos_token_id] + src_ids + [tokenizer.eos_token_id]
    
    src_tensor = torch.tensor(src_ids).unsqueeze(0).to(device) # (1, seq_len)
    
    # Source Mask
    src_mask = (src_tensor != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2) 
    
    # Encode
    with torch.no_grad():
        memory = model.encode(src_tensor, src_mask)
    
    # Decode
    ys = torch.ones(1, 1).fill_(tokenizer.bos_token_id).type(torch.long).to(device)
    
    for i in range(max_len - 1):
        sz = ys.size(1)
        tgt_mask = torch.triu(torch.ones(sz, sz, device=device)).transpose(0, 1).type(torch.bool)
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)
        
        with torch.no_grad():
            out = model.decode(ys, memory, src_mask=src_mask, tgt_mask=tgt_mask)
            logits = model.projection(out[:, -1])
        
        next_word = logits.argmax(dim=1).item()
        
        if next_word == tokenizer.eos_token_id:
            break
            
        ys = torch.cat([ys, torch.ones(1, 1).to(device).fill_(next_word).long()], dim=1)
    
    tokens = ys[0, 1:].tolist()
    return tokenizer.decode(tokens)

def main():
    parser = argparse.ArgumentParser(description="Run qualitative translation tests")
    parser.add_argument("--config", type=str, default="transformer/configs/wmt17.yaml", help="Path to config file")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--output", type=str, default="qualitative_report.txt", help="Output file path")
    args = parser.parse_args()

    # Setup
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    # Load Config
    if not os.path.exists(args.config):
         # Try relative path
         args.config = os.path.join(os.getcwd(), args.config)
    
    config = load_config(args.config)

    # Load Model
    model, tokenizer = load_model_and_tokenizer(config, args.checkpoint, DEVICE)

    # Test Sentences (German)
    test_sentences = [
        "Hallo Welt.",
        "Die Katze sitzt auf der Matte.",
        "Wie geht es dir heute?",
        "Ich bin müde, weil ich gestern bis spät in die Nacht gearbeitet habe.",
        "Künstliche Intelligenz wird die Welt verändern.",
        "Der Mann sah den Jungen mit dem Fernrohr.",
        "Das Wetter ist heute sehr schön und die Sonne scheint.",
        "Können Sie mir bitte sagen, wie ich zum Bahnhof komme?",
        "Maschinelles Lernen ist ein faszinierendes Forschungsfeld.",
        "Obwohl es regnete, gingen wir im Park spazieren."
    ]

    results = []
    print("\nStarting Qualitative Test...\n")
    
    for src in tqdm(test_sentences):
        translation = translate(model, tokenizer, src, DEVICE, max_len=config.get("max_seq_length", 100))
        results.append((src, translation))
        print(f"Src: {src}")
        print(f"Hyp: {translation}")
        print("-" * 30)

    # Save to file
    with open(args.output, "w") as f:
        f.write(f"Qualitative Translation Report\n")
        f.write(f"Date: {os.popen('date').read().strip()}\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Config: {args.config}\n")
        f.write("=" * 50 + "\n\n")
        
        for src, hyp in results:
            f.write(f"Source (DE): {src}\n")
            f.write(f"Transl (EN): {hyp}\n")
            f.write("-" * 50 + "\n")
            
    print(f"\nReport saved to {args.output}")

if __name__ == "__main__":
    main()
