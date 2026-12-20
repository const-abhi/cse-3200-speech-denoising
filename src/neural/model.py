import torch
import torch.nn as nn


class Denoiser(nn.Module):
    def __init__(self, bins=257, hidden=128, k=5):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(bins, hidden, k, padding=p), nn.ReLU(),
            nn.Conv1d(hidden, hidden, k, padding=p), nn.ReLU(),
            nn.Conv1d(hidden, bins, k, padding=p), nn.Sigmoid(),
        )

    def forward(self, mag):                  # mag: (batch, bins, frames)
        return self.net(torch.log1p(mag))    # mask between 0 and 1
