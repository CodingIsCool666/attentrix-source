"""Temporal CMOSE OpenFace engagement model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TemporalCandidate:
    """Configuration for a temporal OpenFace CMOSE model."""

    candidate_id: str
    rnn_type: str
    hidden_dim: int
    num_layers: int
    dropout: float
    static_feature_set: str = "none"
    lr: float = 0.001
    weight_decay: float = 0.0001


def candidate_from_mapping(config: dict[str, object]) -> TemporalCandidate:
    """Build a candidate config from a checkpoint/config mapping."""
    return TemporalCandidate(
        candidate_id=str(config["candidate_id"]),
        rnn_type=str(config["rnn_type"]),
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
        static_feature_set=str(config.get("static_feature_set", "none")),
        lr=float(config.get("lr", 0.001)),
        weight_decay=float(config.get("weight_decay", 0.0001)),
    )


def build_temporal_openface_model(input_dim: int, static_dim: int, candidate: TemporalCandidate):
    """Return the BiRNN-attention classifier used by the CMOSE temporal baseline."""
    from torch import nn

    class TemporalOpenFaceModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            rnn_type = candidate.rnn_type.lower()
            if rnn_type == "gru":
                rnn_cls = nn.GRU
            elif rnn_type == "lstm":
                rnn_cls = nn.LSTM
            else:
                raise ValueError(f"Unsupported temporal RNN type: {candidate.rnn_type}")

            self.rnn = rnn_cls(
                input_size=input_dim,
                hidden_size=candidate.hidden_dim,
                num_layers=candidate.num_layers,
                batch_first=True,
                dropout=candidate.dropout if candidate.num_layers > 1 else 0.0,
                bidirectional=True,
            )
            temporal_dim = candidate.hidden_dim * 2
            self.attention = nn.Sequential(
                nn.Linear(temporal_dim, candidate.hidden_dim),
                nn.Tanh(),
                nn.Linear(candidate.hidden_dim, 1),
            )
            self.static_branch = None
            static_out = 0
            if static_dim > 0:
                static_out = 128
                self.static_branch = nn.Sequential(
                    nn.Linear(static_dim, static_out),
                    nn.ReLU(),
                    nn.Dropout(candidate.dropout),
                )
            self.classifier = nn.Sequential(
                nn.LayerNorm(temporal_dim + static_out),
                nn.Dropout(candidate.dropout),
                nn.Linear(temporal_dim + static_out, candidate.hidden_dim),
                nn.ReLU(),
                nn.Dropout(candidate.dropout),
                nn.Linear(candidate.hidden_dim, 4),
            )

        def forward(self, sequence, static_features):
            import torch

            rnn_output, _ = self.rnn(sequence)
            attention_logits = self.attention(rnn_output).squeeze(-1)
            weights = torch.softmax(attention_logits, dim=1).unsqueeze(-1)
            pooled = (rnn_output * weights).sum(dim=1)
            if self.static_branch is not None:
                pooled = torch.cat([pooled, self.static_branch(static_features)], dim=1)
            return self.classifier(pooled)

    return TemporalOpenFaceModel()
