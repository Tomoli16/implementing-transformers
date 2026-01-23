import torch
import torch.nn as nn
import math

class Embeddings(nn.Module):
    """
    Standard Word Embeddings with scaling by sqrt(d_model).
    """
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.lut = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        # x: (batch_size, seq_len)
        return self.lut(x) * math.sqrt(self.d_model)
