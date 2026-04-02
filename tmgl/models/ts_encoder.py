import math

import torch
import torch.nn as nn


class RecurrentTemporalEncoder(nn.Module):
    def __init__(
        self,
        rnn_cls,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.1,
        bidirectional=True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.output_dim = hidden_size * self.num_directions
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

    def _pool_hidden_state(self, h_n):
        if self.bidirectional:
            forward_final = h_n[-2]
            backward_final = h_n[-1]
            return torch.cat([forward_final, backward_final], dim=-1)
        return h_n[-1]

    def forward(self, x):
        output, state = self.rnn(x)
        if isinstance(state, tuple):
            h_n = state[0]
        else:
            h_n = state
        pooled = self._pool_hidden_state(h_n)
        return output, pooled


class TemporalConvBlock(nn.Module):
    def __init__(self, channels, dilation, dropout=0.1):
        super().__init__()
        padding = dilation
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        out = self.block(x)
        if out.size(-1) != x.size(-1):
            out = out[..., : x.size(-1)]
        return self.norm(out + x)


class TemporalConvEncoder(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.output_dim = hidden_size
        self.input_proj = nn.Conv1d(input_size, hidden_size, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TemporalConvBlock(hidden_size, dilation=2 ** idx, dropout=dropout) for idx in range(num_layers)]
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        output = x.transpose(1, 2)
        pooled = output.mean(dim=1)
        return output, pooled


class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerTemporalEncoder(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1, num_heads=4):
        super().__init__()
        if hidden_size % num_heads != 0:
            num_heads = 1
        self.output_dim = hidden_size
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.positional_encoding = PositionalEncoding(hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.positional_encoding(x)
        output = self.norm(self.encoder(x))
        pooled = output.mean(dim=1)
        return output, pooled


class TSEncoder(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.1,
        bidirectional=True,
        encoder_type="lstm",
        num_heads=4,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional if encoder_type in {"lstm", "gru"} else False

        if encoder_type == "lstm":
            self.encoder = RecurrentTemporalEncoder(
                nn.LSTM,
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                bidirectional=bidirectional,
            )
        elif encoder_type == "gru":
            self.encoder = RecurrentTemporalEncoder(
                nn.GRU,
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                bidirectional=bidirectional,
            )
        elif encoder_type == "tcn":
            self.encoder = TemporalConvEncoder(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            )
        elif encoder_type == "transformer":
            self.encoder = TransformerTemporalEncoder(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                num_heads=num_heads,
            )
        else:
            raise ValueError(f"Unsupported ts encoder type: {encoder_type}")

        self.output_dim = self.encoder.output_dim

    def forward(self, x):
        return self.encoder(x)
