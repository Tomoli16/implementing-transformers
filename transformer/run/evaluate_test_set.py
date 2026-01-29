import sys
import os
import torch
from datasets import load_dataset
from transformers import GPT2Tokenizer
import sacrebleu
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from transformer.modelling.transformer import Transformer

# Configuration (Must match wmt17_sinusoidal.yaml)
MAX_SEQ_LENGTH = 100
D_MODEL = 512
N_HEADS = 8
NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model_and_tokenizer(weights_path, pe_type="sinusoidal"):
    # Load Tokenizer (WMT17 specific)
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
    
    # Initialize Model
    print(f"Initializing Transformer with {pe_type} positional encoding...")
    model = Transformer(
        vocab_size=len(tokenizer),
        d_model=D_MODEL,
        n_heads=N_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        max_len=MAX_SEQ_LENGTH,
        positional_encoding_type=pe_type
    )
    
    # Load Weights
    print(f"Loading weights from {weights_path}...")
    state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    
    return model, tokenizer

def translate_single(model, tokenizer, text, max_len=100):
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

def main():
    if len(sys.argv) < 2:
        print("Usage: python evaluate_test_set.py <path_to_weights.pt> [pe_type]")
        sys.exit(1)
        
    weights_path = sys.argv[1]
    pe_type = "sinusoidal"
    if len(sys.argv) > 2:
        pe_type = sys.argv[2]
    
    # 1. Load Model
    model, tokenizer = load_model_and_tokenizer(weights_path, pe_type=pe_type)
    
    # 2. Translate Test Set
    print("Loading WMT17 Test Data...")
    try:
        dataset = load_dataset("wmt17", "de-en", split="test", trust_remote_code=True, streaming=False) # Not streaming so we know length
        
        # Determine number of samples
        num_samples = len(dataset)
        print(f"Found {num_samples} test samples.")
        
        references = []
        hypotheses = []
        sources = []
        
        print(f"Translating {num_samples} examples...")
        
        # Use tqdm for progress bar
        for item in tqdm(dataset):
            src = item['translation']['de']
            ref = item['translation']['en']
            
            # Translate
            try:
                hyp = translate_single(model, tokenizer, src, max_len=MAX_SEQ_LENGTH)
            except Exception as e:
                print(f"Error translating sentence: {src}. Error: {e}")
                hyp = ""
            
            sources.append(src)
            references.append(ref)
            hypotheses.append(hyp)
                
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # 3. Calculate BLEU
    # SacreBLEU expects list of hypotheses and list of references (where each ref is a list of references)
    # refs = [ [ref_sent1, ref_sent2, ...] ]
    
    refs = [references] 
    
    bleu = sacrebleu.corpus_bleu(hypotheses, refs)
    
    print("\n" + "="*50)
    print(f"BLEU Score on WMT17 Test Set: {bleu.score:.2f}")
    print("="*50)

    # Save to file
    output_file = f"qualitative_report_wmt17_test_{pe_type}.txt"
    with open(output_file, "w") as f:
        f.write(f"BLEU Score: {bleu.score}\n")
        f.write(f"Parameters: {bleu}\n\n")
        for i in range(len(hypotheses)):
            f.write(f"Src: {sources[i]}\n")
            f.write(f"Ref: {references[i]}\n")
            f.write(f"Hyp: {hypotheses[i]}\n")
            f.write("-" * 30 + "\n")
            
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()
