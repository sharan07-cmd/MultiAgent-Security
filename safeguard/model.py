import torch
import torch.nn as nn
from safeguard.config import EMBED_DIM, HIDDEN_DIM, DROPOUT


class GNNDetector(nn.Module):
    def __init__(
        self,
        in_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        # Concatenate self features + neighbor-aggregated features (2 * in_dim)
        self.fc1 = nn.Linear(in_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        h1_in = torch.cat([x, a_norm @ x], dim=-1)
        h = torch.relu(self.fc1(h1_in))
        h = self.dropout(h)

        h2_in = torch.cat([h, a_norm @ h], dim=-1)
        logits = self.fc2(h2_in).squeeze(-1)
        return torch.sigmoid(logits)
