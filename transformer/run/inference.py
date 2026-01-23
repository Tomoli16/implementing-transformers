import sys
import os
import torch
from transformers import GPT2Tokenizer

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from transformer.modelling.transformer import Transformer

# Configuration (Must match training)
MAX_SEQ_LENGTH = 128
D_MODEL = 512
N_HEADS = 8
NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model_and_tokenizer(weights_path):
    # Load Tokenizer
    tokenizer_path = os.path.join(os.path.dirname(__file__), "../../tokenizer_data")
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
    
    # Initialize Model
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
    
    # Load Weights
    print(f"Loading weights from {weights_path}...")
    state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    
    return model, tokenizer

def translate(model, tokenizer, text, max_len=128):
    model.eval()
    
    # Encode Input
    src_ids = tokenizer.encode(text, add_special_tokens=False)
    src_ids = [tokenizer.bos_token_id] + src_ids + [tokenizer.eos_token_id]
    
    src_tensor = torch.tensor(src_ids).unsqueeze(0).to(DEVICE) # (1, seq_len)
    
    # Create Source Mask (Pad Mask)
    # mask is (batch, 1, 1, src_len) to broadcast over heads and query dim
    src_mask = (src_tensor != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2) 
    
    # Encode
    with torch.no_grad():
        memory = model.encode(src_tensor, src_mask)
    
    # Decode
    ys = torch.ones(1, 1).fill_(tokenizer.bos_token_id).type(torch.long).to(DEVICE)
    
    for i in range(max_len - 1):
        sz = ys.size(1)
        # Causal Mask: Lower triangular part is 1
        tgt_mask = torch.triu(torch.ones(sz, sz, device=DEVICE)).transpose(0, 1).type(torch.bool)
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0) # (1, 1, sz, sz)
        
        with torch.no_grad():
            out = model.decode(ys, memory, src_mask=src_mask, tgt_mask=tgt_mask)
            # Project using model.projection on the last token output
            logits = model.projection(out[:, -1])
        
        next_word = logits.argmax(dim=1).item()
        
        if next_word == tokenizer.eos_token_id:
            break
            
        ys = torch.cat([ys, torch.ones(1, 1).to(DEVICE).fill_(next_word).long()], dim=1)
    
    # Decode tokens
    tokens = ys[0, 1:].tolist() # Skip BOS
    return tokenizer.decode(tokens)

if __name__ == "__main__":
    # Determine weights path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.join(script_dir, "../../weights")
    
    # Try to find the checkpoint for epoch 10, or the latest one
    WEIGHTS_PATH = os.path.join(weights_dir, "transformer_epoch_10.pt")
    
    if not os.path.exists(WEIGHTS_PATH):
        if os.path.exists(weights_dir):
            files = [f for f in os.listdir(weights_dir) if f.endswith(".pt") and "transformer" in f]
            if files:
                # Sort by epoch number roughly or just alphabetical
                files.sort() 
                WEIGHTS_PATH = os.path.join(weights_dir, files[-1])
                print(f"Epoch 10 not found. Using latest found: {WEIGHTS_PATH}")
            else:
                print(f"No checkpoint files found in {weights_dir}")
                sys.exit(1)
        else:
            print(f"Weights directory {weights_dir} does not exist.")
            sys.exit(1)

    try:
        model, tokenizer = load_model_and_tokenizer(WEIGHTS_PATH)
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("Translation Model Evaluator (En -> De)")
    print("=" * 50)
    
    test_sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "I am reading a book.",
        "The weather is nice today.",
        "Machine learning is fascinating."
    ]
    
    print("--- Test Examples ---")
    for s in test_sentences:
        trans = translate(model, tokenizer, s)
        print(f"En: {s}")
        print(f"De: {trans}")
        print("-" * 30)

    print("\n--- Interactive Mode ---")
    print("Enter a sentence to translate (or 'q' to quit).")
    while True:
        try:
            text = input("\nInput (En): ")
            if text.lower() in ['q', 'quit', 'exit']:
                break
            if not text.strip():
                continue
                
            trans = translate(model, tokenizer, text)
            print(f"Output (De): {trans}")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error during translation: {e}")
