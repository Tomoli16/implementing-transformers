import os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import GPT2Tokenizer

class TokenizerTrainer:
    def __init__(self, vocab_size=50000):
        self.vocab_size = vocab_size

    def train_and_get_tokenizer(self, corpus_iterator, save_path="tokenizer_data"):
        """
        Trains a BPE tokenizer and returns a transformers.GPT2Tokenizer instance.
        """
        # 1. Define the Tokenizer
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        
        # 2. Train
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=["<|endoftext|>", "[PAD]", "[BOS]", "[EOS]", "[UNK]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )
        
        tokenizer.train_from_iterator(corpus_iterator, trainer=trainer)
        
        # 3. Save to disk so GPT2Tokenizer can load it
        if not os.path.exists(save_path):
            os.makedirs(save_path)
            
        tokenizer.model.save(save_path)
        # BPE model save produces 'vocab.json' and 'merges.txt'
        
        # 4. Load as GPT2Tokenizer
        # GPT2Tokenizer by default uses <|endoftext|> as eos_token.
        # We map our special tokens.
        gpt2_tokenizer = GPT2Tokenizer(
             vocab_file=os.path.join(save_path, "vocab.json"),
             merges_file=os.path.join(save_path, "merges.txt")
        )
        
        # Add special tokens
        gpt2_tokenizer.add_special_tokens({
            "pad_token": "[PAD]",
            "bos_token": "[BOS]",
            "eos_token": "[EOS]",
            "unk_token": "[UNK]"
        })
        
        return gpt2_tokenizer
