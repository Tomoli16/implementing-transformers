import torch
import torch.nn as nn

from modelling.embedding import Embeddings
from modelling.positional_encoding import PositionalEncoding
from modelling.functional import BaseTransformerLayer, TransformerDecoderLayer

class Transformer(nn.Module):
    def __init__(
        self, 
        vocab_size: int, 
        d_model: int, 
        n_heads: int, 
        num_encoder_layers: int, 
        num_decoder_layers: int, 
        dim_feedforward: int, 
        dropout: float = 0.1, 
        max_len: int = 5000
    ):
        super().__init__()
        
        # Shared Embeddings for Encoder and Decoder
        self.embedding = Embeddings(d_model, vocab_size)
        
        # Positional Encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Encoder
        self.encoder_layers = nn.ModuleList([
            BaseTransformerLayer(input_dim=d_model, num_heads=n_heads, feature_dim=dim_feedforward, dropout=dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # Decoder
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(input_dim=d_model, num_heads=n_heads, feature_dim=dim_feedforward, dropout=dropout)
            for _ in range(num_decoder_layers)
        ])
        
        # Final Projection (Pre-Softmax)
        self.projection = nn.Linear(d_model, vocab_size, bias=False)
        
        # Weight Sharing
        # "The same weight matrix is shared between the two embedding layers and the pre-softmax linear transformation."
        self.projection.weight = self.embedding.lut.weight

    def encode(self, src, src_mask=None):
        """
        src: (batch_size, src_len)
        src_mask: (batch_size, 1, 1, src_len) or similar
        """
        x = self.embedding(src)
        x = self.pos_encoding(x)
        
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """
        tgt: (batch_size, tgt_len)
        encoder_output: (batch_size, src_len, d_model)
        src_mask: Mask for encoder_output (memory_mask)
        tgt_mask: Mask for self-attention in decoder (causal + padding)
        """
        x = self.embedding(tgt)
        x = self.pos_encoding(x)
        
        for layer in self.decoder_layers:
            # forward(self, x, encoder_output, encoder_mask=None, attention_mask=None)
            x = layer(x, encoder_output, encoder_mask=src_mask, attention_mask=tgt_mask)
        return x

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        src: (batch_size, src_len)
        tgt: (batch_size, tgt_len)
        src_mask: Mask for src sequence (Padding)
        tgt_mask: Mask for tgt sequence (Causal + Padding)
        """
        # Encode
        memory = self.encode(src, src_mask)
        
        # Decode
        output = self.decode(tgt, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        
        # Project
        logits = self.projection(output)
        return logits
