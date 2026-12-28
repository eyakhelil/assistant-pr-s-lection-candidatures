import torch.nn as nn


class ClassifierHead(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, z):
        return self.net(z)