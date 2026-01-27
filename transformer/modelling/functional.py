import torch.nn as nn
from .attention import MultiHeadAttention
from .feedforward import PositionWiseFeedForward
from .layer_norm import LayerNorm

class BaseTransformerLayer(nn.Module):
    def __init__(self, input_dim: int, num_heads: int, feature_dim: int, dropout: float = 0.1, use_rope: bool = False, max_len: int = 5000):
        super().__init__()
        
        d_model = input_dim
        d_ff = feature_dim
        
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout, use_rope=use_rope, max_len=max_len)
        self.feature_transformation = PositionWiseFeedForward(d_model, d_ff)
        
        # Two LayerNorms
        self.layer_norm_1 = LayerNorm(d_model)
        self.layer_norm_2 = LayerNorm(d_model)
        
        # Dropouts
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # x shape: (batch_size, seq_len, d_model)
        
        # 1. Self-Attention Sublayer
        # Post-Norm: Norm(x + Dropout(Sublayer(x)))
        attn_output = self.self_attention(x, x, x, mask)
        x = self.layer_norm_1(x + self.dropout1(attn_output))
        
        # 2. Feed-Forward Sublayer
        ff_output = self.feature_transformation(x)
        x = self.layer_norm_2(x + self.dropout2(ff_output))
        
        return x

class TransformerDecoderLayer(nn.Module):
    def __init__(self, input_dim: int, num_heads: int, feature_dim: int, dropout: float = 0.1, use_rope: bool = False, max_len: int = 5000):
        super().__init__()
        
        d_model = input_dim
        d_ff = feature_dim
        
        # Self Attention with future masking = True
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout, mask_future=True, use_rope=use_rope, max_len=max_len)
        
        # Encoder Attention (Cross Attention)
        # RoPE is usually not applied in Cross Attention across different sequences (Src vs Tgt)
        self.encoder_attention = MultiHeadAttention(d_model, num_heads, dropout, mask_future=False, use_rope=False, max_len=max_len)
        
        self.feature_transformation = PositionWiseFeedForward(d_model, d_ff)
        
        # Three LayerNorms
        self.layer_norm_1 = LayerNorm(d_model)
        self.layer_norm_2 = LayerNorm(d_model)
        self.layer_norm_3 = LayerNorm(d_model)
        
        # Three Dropouts
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
    def forward(self, x, encoder_output, encoder_mask=None, attention_mask=None):
        # x shape: (batch_size, seq_len, d_model)
        
        # 1. Self-Attention Sublayer (with future masking via self.self_attention)
        # attention_mask is for padding
        attn1 = self.self_attention(x, x, x, attention_mask)
        x = self.layer_norm_1(x + self.dropout1(attn1))
        
        # 2. Encoder-Decoder Attention Sublayer
        # Query comes from decoder (x), Key and Value from encoder (encoder_output)
        attn2 = self.encoder_attention(x, encoder_output, encoder_output, encoder_mask)
        x = self.layer_norm_2(x + self.dropout2(attn2))
        
        # 3. Feed-Forward Sublayer
        ff = self.feature_transformation(x)
        x = self.layer_norm_3(x + self.dropout3(ff))
        
        return x
