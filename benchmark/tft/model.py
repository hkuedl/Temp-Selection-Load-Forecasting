"""Full TFT building blocks, adapted to a direct +24h scalar target.

Architecture reference: Lim et al. (2021), doi:10.1016/j.ijforecast.2021.03.012,
google-research/tft/libs/tft_model.py. Independent PyTorch implementation using
the existing project dependency; no static covariates (zero contexts/states).
"""
import math
import torch
from torch import nn


class GLU(nn.Module):
    def __init__(self, input_size, output_size, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(input_size, 2 * output_size)

    def forward(self, x):
        value, gate = self.projection(self.dropout(x)).chunk(2, dim=-1)
        return value * torch.sigmoid(gate)


class GateAddNorm(nn.Module):
    def __init__(self, size, dropout=0.0):
        super().__init__()
        self.gate = GLU(size, size, dropout)
        self.norm = nn.LayerNorm(size)

    def forward(self, x, skip):
        return self.norm(skip + self.gate(x))


class GRN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size=None, dropout=0.1, context=False):
        super().__init__()
        output_size = output_size or hidden_size
        self.skip = nn.Identity() if input_size == output_size else nn.Linear(input_size, output_size)
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.context = nn.Linear(hidden_size, hidden_size, bias=False) if context else None
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.gate = GLU(hidden_size, output_size, dropout)
        self.norm = nn.LayerNorm(output_size)

    def forward(self, x, context=None):
        z = self.fc1(x)
        if context is not None and self.context is not None:
            z = z + self.context(context)
        return self.norm(self.skip(x) + self.gate(self.fc2(torch.nn.functional.elu(z))))


class VariableSelectionNetwork(nn.Module):
    def __init__(self, n_variables, size, dropout):
        super().__init__()
        self.logits = GRN(n_variables * size, size, n_variables, dropout, context=True)
        self.transforms = nn.ModuleList([GRN(size, size, dropout=dropout) for _ in range(n_variables)])

    def forward(self, embedded, available, context):
        # Sanitize BEFORE the joint logits GRN: masking only the final temperature
        # logit would still let its placeholder alter the calendar selection logits.
        embedded = torch.where(available.unsqueeze(-1), embedded, torch.zeros_like(embedded))
        logits = self.logits(embedded.flatten(-2), context)
        logits = logits.masked_fill(~available, -torch.inf)
        weights = torch.softmax(logits, dim=-1)
        transformed = torch.stack([grn(embedded[..., j, :]) for j, grn in enumerate(self.transforms)], dim=-2)
        return (weights.unsqueeze(-1) * transformed).sum(-2), weights


class InterpretableMultiHeadAttention(nn.Module):
    """Head-specific Q/K, shared V, mean of heads (not concatenated values)."""
    def __init__(self, size, heads, dropout):
        super().__init__()
        if size % heads:
            raise ValueError('hidden size must be divisible by number of heads')
        self.heads, self.head_size = heads, size // heads
        self.query = nn.Linear(size, size, bias=False)
        self.key = nn.Linear(size, size, bias=False)
        self.value = nn.Linear(size, self.head_size, bias=False)
        self.output = nn.Linear(self.head_size, size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, query_start=168):
        b, length, _ = x.shape
        # Only decoder queries are needed; equivalent to slicing full causal
        # self-attention outputs, with substantially less memory.
        q = self.query(x[:, query_start:]).view(b, -1, self.heads, self.head_size).transpose(1, 2)
        k = self.key(x).view(b, length, self.heads, self.head_size).transpose(1, 2)
        v = self.value(x).unsqueeze(1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)
        mask = torch.arange(length, device=x.device)[None, :] > torch.arange(query_start, length, device=x.device)[:, None]
        weights = torch.softmax(scores.masked_fill(mask, -torch.inf), dim=-1)
        heads = self.dropout(weights @ v).mean(dim=1)
        return self.dropout(self.output(heads)), weights, mask


class TFTDirect24(nn.Module):
    ENCODER_VARIABLES = ('load', 'hour', 'weekday', 'holiday')
    DECODER_VARIABLES = ('hour', 'weekday', 'holiday', 'temperature')

    def __init__(self, hidden_size=64, attention_heads=4, dropout=0.1):
        super().__init__()
        h = hidden_size
        self.hidden_size = h
        self.calendar_embeddings = nn.ModuleList([nn.Embedding(n, h) for n in (24, 7, 2)])
        self.load_embedding = nn.Linear(1, h)
        self.temperature_embedding = nn.Linear(1, h)
        self.history_vsn = VariableSelectionNetwork(4, h, dropout)
        self.future_vsn = VariableSelectionNetwork(4, h, dropout)
        self.encoder = nn.LSTM(h, h, num_layers=1, batch_first=True)
        self.decoder = nn.LSTM(h, h, num_layers=1, batch_first=True)
        self.lstm_skip = GateAddNorm(h, dropout)
        self.static_enrichment = GRN(h, h, dropout=dropout, context=True)
        self.attention = InterpretableMultiHeadAttention(h, attention_heads, dropout)
        self.attention_skip = GateAddNorm(h, dropout)
        self.positionwise = GRN(h, h, dropout=dropout)
        self.output_skip = GateAddNorm(h)
        self.head = nn.Linear(h, 1)
        mask = torch.zeros(24, 4, dtype=torch.bool)
        mask[:, :3] = True
        mask[-1, 3] = True
        self.register_buffer('future_availability', mask)

    def forward(self, batch, return_interpretation=False):
        enc, dec = batch['encoder'], batch['decoder']
        if enc.shape[1:] != (168, 4) or dec.shape[1:] != (24, 4):
            raise ValueError('expected encoder [B,168,4], decoder [B,24,4]')
        available = self.future_availability.unsqueeze(0).expand(len(enc), -1, -1)
        supplied = batch['temperature_mask'].bool()
        if supplied.shape != dec.shape[:2] or not torch.equal(supplied, available[:, :, 3]):
            raise ValueError('temperature availability must be false at steps 1–23 and true at 24')
        # Even NaN/Inf placeholders cannot enter a projection or gradient path.
        temperature = torch.where(supplied.unsqueeze(-1), dec[:, :, 3:4], torch.zeros_like(dec[:, :, 3:4]))
        hist_emb = torch.stack([self.load_embedding(enc[:, :, :1])] +
                              [e(enc[:, :, j+1].long()) for j, e in enumerate(self.calendar_embeddings)], dim=-2)
        fut_emb = torch.stack([e(dec[:, :, j].long()) for j, e in enumerate(self.calendar_embeddings)] +
                             [self.temperature_embedding(temperature)], dim=-2)
        zero_context = enc.new_zeros(len(enc), 1, self.hidden_size)
        history, hist_weights = self.history_vsn(hist_emb, torch.ones_like(enc, dtype=torch.bool), zero_context)
        future, fut_weights = self.future_vsn(fut_emb, available, zero_context)
        zero_state = enc.new_zeros(1, len(enc), self.hidden_size)
        hist_lstm, state = self.encoder(history, (zero_state, zero_state))
        fut_lstm, _ = self.decoder(future, state)
        temporal = self.lstm_skip(torch.cat([hist_lstm, fut_lstm], dim=1), torch.cat([history, future], dim=1))
        enriched = self.static_enrichment(temporal, zero_context)
        attended, attn_weights, attn_mask = self.attention(enriched)
        attended = self.attention_skip(attended, enriched[:, 168:])
        decoded = self.output_skip(self.positionwise(attended), temporal[:, 168:])
        prediction = self.head(decoded[:, -1])
        if return_interpretation:
            return prediction, {'history_vsn': hist_weights, 'future_vsn': fut_weights,
                                'attention': attn_weights, 'attention_mask': attn_mask,
                                'decoder_hidden': decoded}
        return prediction
