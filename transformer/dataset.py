import torch
from torch.utils.data import Dataset

class TranslationDataset(Dataset):
    def __init__(self, dataset, tokenizer, max_seq_length=50):
        """
        dataset: list of tuples (src_text, tgt_text)
        tokenizer: logic to encode text
        """
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        
        # Ensure special tokens exist or we use defaults 
        # For GPT2Tokenizer
        if self.tokenizer.pad_token is None:
             self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
             
        # We need check if BOS/EOS exist.
        if self.tokenizer.bos_token is None:
            self.tokenizer.add_special_tokens({'bos_token': '[BOS]'})
        if self.tokenizer.eos_token is None:
            self.tokenizer.add_special_tokens({'eos_token': '[EOS]'})
            
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        src_text, tgt_text = self.dataset[idx]

        bos_token_id = self.tokenizer.bos_token_id
        eos_token_id = self.tokenizer.eos_token_id
        pad_token_id = self.tokenizer.pad_token_id
        
        # Encode source
        # We handle tokenization manually to ensure correct special token placement for Transformer
        src_ids = self.tokenizer.encode(src_text, add_special_tokens=False)
        src_ids = src_ids[:self.max_seq_length - 2]
        src_ids = [bos_token_id] + src_ids + [eos_token_id]
        
        n_pad_src = self.max_seq_length - len(src_ids)
        src_ids = src_ids + [pad_token_id] * n_pad_src
        
        # Encode Target
        tgt_ids_raw = self.tokenizer.encode(tgt_text, add_special_tokens=False)
        tgt_ids_raw = tgt_ids_raw[:self.max_seq_length - 1]
        
        # Decoder Input: [BOS] target
        decoder_input_ids = [bos_token_id] + tgt_ids_raw
        n_pad_dec = self.max_seq_length - len(decoder_input_ids)
        decoder_input_ids = decoder_input_ids + [pad_token_id] * n_pad_dec
        
        # Label: target [EOS]
        label_ids = tgt_ids_raw + [eos_token_id]
        label_ids = label_ids + [pad_token_id] * n_pad_dec
        
        return {
            "encoder_input": torch.tensor(src_ids, dtype=torch.long),
            "decoder_input": torch.tensor(decoder_input_ids, dtype=torch.long),
            "label": torch.tensor(label_ids, dtype=torch.long),
            "src_mask": (torch.tensor(src_ids) != pad_token_id).unsqueeze(0).unsqueeze(0),
            "tgt_mask": (torch.tensor(decoder_input_ids) != pad_token_id).unsqueeze(0).unsqueeze(0)
        }
