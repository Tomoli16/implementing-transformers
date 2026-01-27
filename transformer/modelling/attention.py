import torch
import torch.nn as nn
import math
from .positional_encoding import RotaryEmbedding, apply_rotary_pos_emb

class Attention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism.
    Can handle padding masks and future/causal masks.
    """
    def __init__(self, mask_future=False):
        super().__init__()
        self.mask_future = mask_future

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch_size, seq_len_q, d_model)
            key:   (batch_size, seq_len_k, d_model)
            value: (batch_size, seq_len_v, d_model)
            mask:  (batch_size, seq_len_k) - 1 for valid, 0 for padded
            
        Returns:
            output: (batch_size, seq_len_q, d_model)
        """
        d_k = query.size(-1)
        # 1. Matmul Q and K^T -> (batch_size, seq_len_q, seq_len_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        # 2. Apply Padding Mask
        if mask is not None:
             # mask shape: (batch_size, seq_len_k)
             # unsqueeze to (batch_size, 1, seq_len_k) to broadcast over seq_len_q
             mask_expanded = mask.unsqueeze(1)
             scores = scores.masked_fill(mask_expanded == 0, -1e9)

        # 3. Apply Future (Causal) Mask
        if self.mask_future:
            seq_len_q = query.size(1)
            seq_len_k = key.size(1)
            # Create a lower triangular matrix: 1s where we can attend, 0s where we cannot (future)
            # (seq_len_q, seq_len_k)
            causal_mask = torch.tril(torch.ones((seq_len_q, seq_len_k), device=scores.device)).bool()
            
            # Broadcast to batch size (1, seq_len_q, seq_len_k)
            # We want to mask places where causal_mask is 0 (False)
            scores = scores.masked_fill(causal_mask.unsqueeze(0) == 0, -1e9)
        
        # 4. Softmax
        attn_probs = torch.softmax(scores, dim=-1)
        
        # 5. Matmul with Values
        output = torch.matmul(attn_probs, value)
        return output

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention block as described in "Attention Is All You Need".
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, mask_future: bool = False, use_rope: bool = False, max_len: int = 5000):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.mask_future = mask_future
        self.use_rope = use_rope
        
        # Linear projections for Query, Key, and Value
        # Exercise says: "Hint: the projections do not have a bias component"
        self.query_transform = nn.Linear(d_model, d_model, bias=False)
        self.key_transform = nn.Linear(d_model, d_model, bias=False)
        self.value_transform = nn.Linear(d_model, d_model, bias=False)
        
        # Final linear projection
        self.output_transform = nn.Linear(d_model, d_model, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        
        if self.use_rope:
             self.rotary_emb = RotaryEmbedding(self.d_k, max_seq_len=max_len)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Computes scaled dot-product attention:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        """
        # Q, K, V shape: (batch_size, num_heads, seq_len, d_k)
        
        # 1. Matmul Q and K^T
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 2. Apply Padding Mask (provided externally)
        if mask is not None:
             # mask shape: (batch_size, seq_len_k) or (batch_size, 1, 1, seq_len_k)
             if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)
             
             # Use -1e4 instead of -1e9 to prevent overflow in FP16 (min value is -65504)
             attn_scores = attn_scores.masked_fill(mask == 0, -1e4)
        
        # 3. Apply Future (Causal) Mask
        if self.mask_future:
            seq_len_q = Q.size(-2)
            seq_len_k = K.size(-2)
            causal_mask = torch.tril(torch.ones((seq_len_q, seq_len_k), device=attn_scores.device)).bool()
            # Use -1e4 instead of -1e9 for FP16 stability
            attn_scores = attn_scores.masked_fill(causal_mask == 0, -1e4)
        
        # 4. Softmax
        attn_probs = torch.softmax(attn_scores, dim=-1)
        
        # 5. Dropout
        attn_probs = self.dropout(attn_probs)
        
        # 6. Matmul with V
        output = torch.matmul(attn_probs, V)
        return output

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # 1. Linear projections
        Q = self.query_transform(query)
        K = self.key_transform(key)
        V = self.value_transform(value)
        
        # 2. Split heads
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply RoPE if enabled
        if self.use_rope:
             msg_seq_len = Q.shape[-2]
             cos, sin = self.rotary_emb(Q, msg_seq_len)
             # Move cos, sin to same device as Q, K if not already (register_buffer handles it usually)
             Q, K = apply_rotary_pos_emb(Q, K, cos, sin)

        # 3. Scaled Dot-Product Attention
        output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 4. Concatenate heads
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 5. Final linear projection
        output = self.output_transform(output)
        
        return output
