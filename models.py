"""Model definitions: LSTM and Linear frame-level classifiers."""
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class LSTMClassifier(nn.Module):
    """Single-layer LSTM that emits a class logit at every time step."""

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out)  # [batch, seq_len, num_classes]


class LinearClassifier(nn.Module):
    """Per-frame linear readout (no temporal context)."""

    def __init__(self, input_size, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_size, num_classes)

    def forward(self, x):
        # x: [batch, seq_len, input_size]
        return self.fc(x)  # [batch, seq_len, num_classes]


class CaDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_model(name: str, n_features: int, n_classes: int, hidden_size: int = 128):
    """Factory: return a model instance by name.

    Parameters
    ----------
    name : {"lstm", "linear"}
    """
    name = name.lower()
    if name == "lstm":
        return LSTMClassifier(n_features, hidden_size, n_classes)
    if name == "linear":
        return LinearClassifier(n_features, n_classes)
    raise ValueError(f"Unknown model '{name}'. Choose 'lstm' or 'linear'.")
