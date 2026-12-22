"""The classifier used for both streams."""

from __future__ import annotations

import torch
from torch import nn


def time_shift(x: torch.Tensor, fraction: float) -> torch.Tensor:
    """Shift each example in time by a random amount, wrapping round the ends."""
    limit = int(fraction * x.shape[-1])
    if limit == 0:
        return x
    shifts = torch.randint(-limit, limit + 1, (len(x),)).tolist()
    return torch.stack([torch.roll(example, s, dims=-1) for example, s in zip(x, shifts)])


def conv_block(channels_in: int, channels_out: int) -> list[nn.Module]:
    return [
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    ]


class LetterCNN(nn.Module):
    """Two convolution blocks, then a small classifier.

    Input: (batch, channels, features, frames). The adaptive pool gives a fixed
    size whatever the input, so audio and video use the same architecture and
    differences between them come from the features.
    """

    def __init__(
        self,
        channels_in: int,
        classes: int = 25,
        width: int = 64,
        pool: tuple[int, int] = (4, 8),
        dropout: float = 0.5,
        shift: float = 0.1,
    ) -> None:
        super().__init__()
        self.shift = shift
        self.features = nn.Sequential(
            *conv_block(channels_in, width), *conv_block(width, width), nn.AdaptiveMaxPool2d(pool)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * pool[0] * pool[1], 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            x = time_shift(x, self.shift)
        return self.classifier(self.features(x))
