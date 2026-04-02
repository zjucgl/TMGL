import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, hidden_dim, num_heads=4, dropout=0.1):
        super(CrossModalAttention, self).__init__()
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.key_proj = nn.Linear(key_dim, hidden_dim)
        self.value_proj = nn.Linear(value_dim, hidden_dim)

        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, query, key, value, return_attention=False):
        q = self.query_proj(query)
        k = self.key_proj(key)
        v = self.value_proj(value)
        attn_output, attn_weights = self.multihead_attn(
            q,
            k,
            v,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        x = self.norm(q + self.dropout(attn_output))
        x = self.norm2(x + self.ffn(x))
        if return_attention:
            return x, attn_weights
        return x


class TemporalFusion(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(TemporalFusion, self).__init__()
        self.fusion = nn.Linear(input_dim * 2, output_dim)
        self.activation = nn.ReLU()

    def forward(self, h_before, h_after):
        combined = torch.cat([h_before, h_after], dim=-1)
        z_node = self.activation(self.fusion(combined))
        return z_node


class GatedFusion(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.left_proj = nn.Linear(input_dim, output_dim)
        self.right_proj = nn.Linear(input_dim, output_dim)
        self.gate = nn.Sequential(
            nn.Linear(input_dim * 2, output_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, left, right):
        left_proj = self.left_proj(left)
        right_proj = self.right_proj(right)
        gate = self.gate(torch.cat([left, right], dim=-1))
        fused = gate * left_proj + (1.0 - gate) * right_proj
        return self.norm(self.dropout(F.relu(fused)))


class WeightedSumFusion(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.left_proj = nn.Linear(input_dim, output_dim)
        self.right_proj = nn.Linear(input_dim, output_dim)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, left, right):
        left_proj = self.left_proj(left)
        right_proj = self.right_proj(right)
        weight = torch.sigmoid(self.alpha)
        fused = weight * left_proj + (1.0 - weight) * right_proj
        return self.norm(self.dropout(F.relu(fused)))
