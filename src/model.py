from itertools import pairwise

from torch import nn


class SmallModel(nn.Module):
    """Look at one picture and place dots where the object's surface should be."""

    def __init__(self, dots=2048):
        super().__init__()
        sizes = [4, 16, 32, 64, 128, 256, 512]
        layers = []
        for before, after in pairwise(sizes):
            layers += [
                nn.Conv2d(before, after, 3, stride=2, padding=1),
                nn.GroupNorm(8, after),
                nn.ReLU(),
            ]
        self.look = nn.Sequential(*layers, nn.Flatten())
        self.place = nn.Sequential(
            nn.Linear(512 * 4 * 4, 1024), nn.ReLU(), nn.Linear(1024, dots * 3)
        )

    def forward(self, images):
        return self.place(self.look(images / 255)).unflatten(1, (-1, 3))
