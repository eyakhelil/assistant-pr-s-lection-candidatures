import torch.nn as nn


class MLPEncoder(nn.Module):
    """Projette une modalité vers une représentation de dimension d."""

    def __init__(self, d_in, d, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, d), nn.ReLU())

    def forward(self, x):
        return self.net(x)