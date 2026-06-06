from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DeviceLike = torch.device | str


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding, same as notebook implementation."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [seq_len, batch, d_model]
        return x + self.pe[: x.size(0), :]


class MultiHeadAttention(nn.Module):
    """Multi-head attention with stored attention weights (for completeness)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.attention_weights: torch.Tensor | None = None

    def scaled_dot_product_attention(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention_weights = F.softmax(scores, dim=-1)
        self.attention_weights = attention_weights
        attention_weights = self.dropout(attention_weights)
        output = torch.matmul(attention_weights, V)
        return output, attention_weights

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = query.size(0)
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        attention_output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(attention_output)
        return output, attention_weights


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_output, attention_weights = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x, attention_weights


class DDoSTransformerClassifier(nn.Module):
    """Same model architecture as in the notebook, tailored for inference."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 512,
        max_seq_len: int = 512,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_classes = num_classes

        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        self.encoder_layers = nn.ModuleList(
            [TransformerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.protocol_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feature_attention = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )
        self.anomaly_scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        batch_size, seq_len, _ = x.shape
        x = self.input_projection(x)
        x = x.transpose(0, 1)
        x = self.pos_encoding(x)
        x = x.transpose(0, 1)
        x = self.dropout(x)
        layer_attention_weights: List[torch.Tensor] = []
        for encoder_layer in self.encoder_layers:
            x, attention_weights = encoder_layer(x)
            if return_attention:
                layer_attention_weights.append(attention_weights)
        protocol_output, protocol_attention = self.protocol_attention(x, x, x)
        if return_attention:
            layer_attention_weights.append(protocol_attention)
        feature_output, feature_attention_weights = self.feature_attention(x, x, x)
        if return_attention:
            layer_attention_weights.append(feature_attention_weights)
        pooled_output = torch.mean(feature_output, dim=1)
        classification_logits = self.classifier(pooled_output)
        anomaly_score = self.anomaly_scorer(pooled_output)
        if return_attention:
            return classification_logits, anomaly_score, layer_attention_weights
        return classification_logits, anomaly_score


class InferenceScaler:
    """Simple scaler that matches the StandardScaler used at training time.

    It applies: (x - mean) / scale element-wise.
    """

    def __init__(self, mean: List[float], scale: List[float]) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.scale = torch.tensor(scale, dtype=torch.float32)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., num_features] -> same shape, standardized."""
        return (x - self.mean) / self.scale


class DDoSRuntimeModel:
    """Wrapper around the Transformer + scaler + feature ordering for inference."""

    def __init__(
        self,
        model: DDoSTransformerClassifier,
        scaler: InferenceScaler,
        selected_features: List[str],
        device: torch.device,
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.selected_features = selected_features
        self.device = device

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: DeviceLike | None = None,
    ) -> "DDoSRuntimeModel":
        checkpoint_path = Path(checkpoint_path)
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)

        ckpt = torch.load(checkpoint_path, map_location="cpu")
        config: Dict = ckpt["model_config"]
        selected_features: List[str] = ckpt["selected_features"]
        scaler_params: Dict = ckpt["scaler_params"]

        model = DDoSTransformerClassifier(**config)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()

        scaler = InferenceScaler(mean=scaler_params["mean"], scale=scaler_params["scale"])
        return cls(model=model, scaler=scaler, selected_features=selected_features, device=device)

    @torch.no_grad()
    def predict_proba(
        self,
        feature_vector: List[float] | torch.Tensor,
        sequence_length: int = 32,
    ) -> Tuple[float, float]:
        """Run a single-sample prediction.

        Returns (attack_probability, anomaly_score).
        """

        if not isinstance(feature_vector, torch.Tensor):
            x = torch.tensor(feature_vector, dtype=torch.float32)
        else:
            x = feature_vector.to(torch.float32)

        if x.numel() != len(self.selected_features):
            raise ValueError(
                f"Feature vector length {x.numel()} does not match expected {len(self.selected_features)}"
            )

        x = self.scaler.transform(x)
        x = x.unsqueeze(0).repeat(sequence_length, 1).unsqueeze(0)
        x = x.to(self.device)
        logits, anomaly = self.model(x)
        probs = F.softmax(logits, dim=1)[0]
        attack_prob = float(probs[1].item())
        anomaly_score = float(anomaly[0, 0].item())
        return attack_prob, anomaly_score


__all__ = [
    "DDoSTransformerClassifier",
    "DDoSRuntimeModel",
]
