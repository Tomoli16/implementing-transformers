import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Positional Encoding module injects some information about the relative or absolute position of
    the tokens in the sequence. The positional encodings have the same dimension d_model as the 
    embeddings, so that the two can be summed.
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create a buffer for the PE matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Calculate the division term: 10000^(-2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0) # Shape: (1, max_len, d_model)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Inputs:
            x: tensor of shape (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=5000):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len, dtype=torch.float)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        # Reshape for broadcasting: [1, 1, max_seq_len, dim]
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, x, seq_len):
        # x: [batch, num_heads, seq_len, head_dim]
        # Return cos, sin for the requested sequence length
        # Check if we need to extend the cache (simple dynamic resizing if needed, but for now assuming max_seq_len is enough or we error out/resize)
        if seq_len > self.cos_cached.shape[2]:
             # Recompute if needed, but for this exercise we stick to pre-allocation or crash
             # Just slice what we need
             pass
        return self.cos_cached[:, :, :seq_len, ...], self.sin_cached[:, :, :seq_len, ...]

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    """
    Applies Rotary Position Embedding to query and key tensors.
    Args:
        q: Query tensor of shape [batch, num_heads, seq_len, head_dim]
        k: Key tensor of shape [batch, num_heads, seq_len, head_dim]
        cos: Cosine tensor of shape [..., seq_len, head_dim]
        sin: Sine tensor of shape [..., seq_len, head_dim]
    """
    # Note: cos and sin are broadcastable
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)
