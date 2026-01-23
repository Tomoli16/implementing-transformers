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

# Configuration (Must match training in train_wmt.py)
MAX_SEQ_LENGTH = 100
D_MODEL = 512
N_HEADS = 8
NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model_and_tokenizer(weights_path):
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

def translate_batch(model, tokenizer, src_texts, max_len=100):
    model.eval()
    batch_size = len(src_texts)
    
    # Tokenize batch
    encodings = tokenizer(src_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    src_tensor = encodings.input_ids.to(DEVICE) # (batch, seq_len)
    
    # Create Source Mask (Pad Mask)
    # (batch, 1, 1, src_len)
    src_mask = (src_tensor != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2)
    
    # Add BOS/EOS manually if tokenizer didn't (GPT2Tokenizer doesn't add them by default in __call__)
    # But for batching, let's assume we handle it carefully or rely on the tokenizer doing it if configured.
    # The current tokenizer setup adds special tokens into internal dict but GPT2Tokenizer usually needs explicit adding
    # Let's do manual BOS prepending to match training logic: [BOS] text ...
    
    # Re-doing tokenization manually to be safe and match training exactly:
    # We need: BOS + tokens + EOS (optional for encoder but good practice) + PAD
    # AND we need to handle batch padding correctly.
    
    # Let's stick to the method used in single inference but batched:
    # It is harder to implement correct batched beam search or greedy decoding from scratch here without complex code.
    # For BLEU evaluation, we will iterate one by one or small batches to keep it simple and correct.
    pass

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
    # 1. Load Model
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.join(script_dir, "../../weights_wmt17")
    WEIGHTS_PATH = os.path.join(weights_dir, "wmt17_epoch_1.pt")
    
    if not os.path.exists(WEIGHTS_PATH):
        print("Checkpoint not found.")
        return

    model, tokenizer = load_model_and_tokenizer(WEIGHTS_PATH)

    # 2. Load Validation Data
    print("Loading Validation Data...")
    try:
        dataset = load_dataset("wmt17", "de-en", split="validation", trust_remote_code=True, streaming=True)
        # Take a subset for quick BLEU evaluation (e.g., 100 sentences)
        # Full validation set takes too long with greedy decoding python loop
        EVAL_SIZE = 100
        data_iter = iter(dataset)
        references = []
        hypotheses = []
        sources = []
        
        print(f"Translating {EVAL_SIZE} examples...")
        for _ in tqdm(range(EVAL_SIZE)):
            try:
                item = next(data_iter)
                src = item['translation']['de']
                ref = item['translation']['en']
                
                # Translate
                hyp = translate_single(model, tokenizer, src)
                
                sources.append(src)
                references.append(ref)
                hypotheses.append(hyp)
            except StopIteration:
                break
                
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # 3. Calculate BLEU
    # SacreBLEU expects list of hypotheses and list of references (where each ref is a list of references)
    # references = [['ref1_sent1', 'ref1_sent2'], ['ref2_sent1', 'ref2_sent2']]... usually just one ref per sent
    
    # Prepare refs for sacrebleu: [ [ref1_s1, ref1_s2], [ref2_s1, ref2_s2] ] if multiple refs
    # Here we have 1 ref per sentence.
    # SacreBLEU expects: [ref_list_1, ref_list_2] where ref_list_i contains reference i for all sentences.
    # We have only 1 reference per sentence.
    # So refs = [ [ref_sent1, ref_sent2, ...] ]
    
    refs = [references] 
    
    bleu = sacrebleu.corpus_bleu(hypotheses, refs)
    
    print("\n" + "="*50)
    print(f"BLEU Score (on {len(hypotheses)} samples): {bleu.score:.2f}")
    print("="*50)
    print("Sample translations:")
    for i in range(min(5, len(hypotheses))):
        print(f"Src: {sources[i]}")
        print(f"Ref: {references[i]}")
        print(f"Hyp: {hypotheses[i]}")
        print("-"*30)

if __name__ == "__main__":
    main()
