import torch.nn as nn
from modelling.attention import MultiHeadAttention
from modelling.feedforward import PositionWiseFeedForward
from modelling.layer_norm import LayerNorm

class BaseTransformerLayer(nn.Module):
    def __init__(self, input_dim: int, num_heads: int, feature_dim: int, dropout: float = 0.1):
        super().__init__()
        
        d_model = input_dim
        d_ff = feature_dim
        
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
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
