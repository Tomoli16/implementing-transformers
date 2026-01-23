import torch
import torch.nn as nn
import math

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
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections for Query, Key, and Value
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Final linear projection
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Computes scaled dot-product attention:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        """
        # Q, K, V shape: (batch_size, num_heads, seq_len, d_k)
        
        # 1. Matmul Q and K^T
        # (batch_size, num_heads, seq_len, d_k) @ (batch_size, num_heads, d_k, seq_len) 
        # -> (batch_size, num_heads, seq_len, seq_len)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 2. Apply mask if provided
        if mask is not None:
             # Mask needs to be broadcastable. 
             # Commonly mask is 0 for positions to mask out, 1 for keep.
             # Or boolean mask where True is "masked out".
             # Assuming standard PyTorch transformer mask style often used: 
             # Mask positions with 0 are masked out (set to -inf)
             # Here we assume mask: (batch_size, 1, 1, seq_len) or similar
             attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # 3. Softmax
        attn_probs = torch.softmax(attn_scores, dim=-1)
        
        # 4. Dropout
        attn_probs = self.dropout(attn_probs)
        
        # 5. Matmul with V
        output = torch.matmul(attn_probs, V)
        return output

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch_size, seq_len_q, d_model)
            key:   (batch_size, seq_len_k, d_model)
            value: (batch_size, seq_len_v, d_model)
            mask:  Tensor for masking (optional)
            
        Returns:
            output: (batch_size, seq_len_q, d_model)
        """
        batch_size = query.size(0)
        
        # 1. Linear projections
        # Shape: (batch_size, seq_len, d_model) -> (batch_size, seq_len, d_model)
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # 2. Split heads
        # Reshape to (batch_size, seq_len, num_heads, d_k)
        # Then transpose to (batch_size, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 3. Scaled Dot-Product Attention
        output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 4. Concatenate heads
        # Transpose back: (batch_size, seq_len, num_heads, d_k)
        # Reshape: (batch_size, seq_len, d_model)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 5. Final linear projection
        output = self.W_o(output)
        
        return output
