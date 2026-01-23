import re
import torch
from torch.utils.data import Dataset
from datasets import load_dataset

class TranslationDataset(Dataset):
    def __init__(self, split='train', max_length=64, tokenizer=None):
        # We load a small slice or the full dataset depending on needs via load_dataset streaming or slices
        # For simplicity in this practical, let's assume we load the dataset via the clean function logic externally
        # or we implement usage of huggingface dataset here.
        pass

# Cleaning Logic
WHITELIST = set("abcdefghijklmnopqrstuvwxyz ÄÖÜäöüß ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?()[]{}:;-&$@#%£€/\|_+*¥")

def clean_text(text):
    # Remove HTML
    text = re.sub(r'<.*?>', '', text)
    # Remove URL
    text = re.sub(r'http\S+', '', text)
    # Filter characters
    return "".join(filter(lambda x: x in WHITELIST, text))

def filter_row(ex):
    src = ex['de'].strip()
    tgt = ex['en'].strip()
    
    # Empty check
    if not src or not tgt:
        return False

    src_words = src.split()
    tgt_words = tgt.split()
    
    len_src = len(src_words)
    len_tgt = len(tgt_words)
    
    # Length Check
    if not (5 <= len_src <= 64): return False
    if not (5 <= len_tgt <= 64): return False
    
    # Ratio Check
    if len_tgt == 0: return False
    ratio = len_src / len_tgt
    if ratio > 1.5 or ratio < (1/1.5): return False
    
    # Unknown tokens check (simple heuristic, maybe skip for now as we don't have vocab yet)
    
    return True

def load_and_clean_dataset(n_samples=None):
    # Load dataset
    ds = load_dataset("wmt17", "de-en", split='train', streaming=True)
    
    cleaned_data = []
    
    # Iterate and clean (taking n_samples)
    count = 0
    for ex in ds:
        # Extract pairs
        pair = ex['translation']
        de = clean_text(pair['de'])
        en = clean_text(pair['en'])
        
        row = {'de': de, 'en': en}
        
        if filter_row(row):
            cleaned_data.append(row)
            count += 1
            if n_samples is not None and count >= n_samples:
                break
                
    return cleaned_data

class TransformerDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        pair = self.data[idx]
        
        # Tokenize (using GPT2Tokenizer logic, it usually handles padding optionally, but we might do it manually or via collate)
        # We need to add BOS and EOS. GPT2Tokenizer usually doesn't have them by default unless added.
        
        # This part depends on how we set up the tokenizer (Ex 2).
        # Assuming tokenizer has .encode() that returns ids.
        
        src_ids = self.tokenizer.encode(pair['de'])
        tgt_ids = self.tokenizer.encode(pair['en'])
        
        return {
            'src': torch.tensor(src_ids),
            'tgt': torch.tensor(tgt_ids)
        }
