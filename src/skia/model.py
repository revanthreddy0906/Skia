"""The classifiers: a multi-view CNN, and a small transformer over the same inputs."""

from functools import partial

import torch
from torch import nn

from .config import CLASSES
from .views import SCALARS, VIEWS


def conv_blocks(channels_in: int, widths: list[int]) -> nn.Sequential:
    # GroupNorm, not BatchNorm: one encoder sees several kinds of view, and BatchNorm would
    # blur their statistics together at prediction time.
    layers, c = [], channels_in
    for w in widths:
        layers += [nn.Conv1d(c, w, 5, padding=2), nn.GroupNorm(4, w), nn.ReLU(),
                   nn.Conv1d(w, w, 5, padding=2), nn.GroupNorm(4, w), nn.ReLU(),
                   nn.MaxPool1d(3, stride=2, padding=1)]
        c = w
    return nn.Sequential(*layers)


class DipEncoder(nn.Module):
    """One view -> one vector. Keeps a coarse position, because where a bump sits matters."""

    def __init__(self, channels: int, widths: list[int], out: int):
        super().__init__()
        self.conv = conv_blocks(channels, widths)
        self.pool = nn.AdaptiveAvgPool1d(6)
        self.out = nn.Sequential(nn.Flatten(), nn.Linear(6 * widths[-1], out), nn.ReLU())

    def forward(self, x):
        if self.training or len(x) < 64:
            return self.out(self.pool(self.conv(x)))
        # Explaining one signal asks about the same picture many times over: read it once.
        once, back = torch.unique(x, dim=0, return_inverse=True)
        return self.out(self.pool(self.conv(once)))[back]


class ExoNet(nn.Module):
    """Multi-view CNN.

    The local, secondary, odd and even views are all pictures of one dip, so they share one
    encoder. That quarters the parameters, and it lets those views benefit from Kepler
    pretraining even though the public Kepler set has no matching views for them. Odd and
    even enter as their difference, which is the thing that matters.
    """

    def __init__(self, n_scalars=len(SCALARS), n_classes=len(CLASSES), width=48, dropout=0.3):
        super().__init__()
        self.whole = DipEncoder(1, [16, 32, 64], width)
        self.dip = DipEncoder(1, [16, 32], width)
        self.centroid = DipEncoder(VIEWS["centroid"][0], [8, 16], 24)
        self.scalars = nn.Sequential(nn.Linear(n_scalars, 32), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(4 * width + 24 + 32, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, n_classes))

        self.n_features = 4 * width + 24 + 32

    def features(self, views, scalars):
        return torch.cat([
            self.whole(views["global"]), self.dip(views["local"]), self.dip(views["secondary"]),
            (self.dip(views["odd"]) - self.dip(views["even"])).abs(),
            self.centroid(views["centroid"]), self.scalars(scalars)], dim=1)

    def forward(self, views, scalars):
        return self.head(self.features(views, scalars))

    def pretrained_parts(self):
        """The parts Kepler pretraining can teach. Fine-tuned at a lower learning rate."""
        return [self.whole, self.dip]

    def all_encoders(self):
        """The parts unlabelled TESS signals can teach: those have every view and number."""
        return [self.whole, self.dip, self.centroid, self.scalars]

    def unknown_to_kepler(self):
        """The parts that read what the Kepler set does not have."""
        return [self.centroid, self.scalars]


class ExoTransformer(nn.Module):
    """Every view cut into patches, all patches read together with attention."""

    def __init__(self, n_scalars=len(SCALARS), n_classes=len(CLASSES), width=64, depth=3,
                 patch=9, dropout=0.2):
        super().__init__()
        self.patch = patch
        self.embed = nn.ModuleDict({
            "global": nn.Linear(patch, width), "dip": nn.Linear(patch, width),
            "centroid": nn.Linear(patch * VIEWS["centroid"][0], width)})
        self.position = nn.ParameterDict({
            v: nn.Parameter(torch.randn(1, n // patch, width) * 0.02) for v, (_, n) in VIEWS.items()})
        self.scalars = nn.Linear(n_scalars, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, n_classes))

        self.n_features = width

    def tokens(self, views, scalars):
        """One vector for the whole signal, one for its numbers, then one per patch, in order."""
        tokens = [self.cls.expand(len(scalars), -1, -1), self.scalars(scalars)[:, None]]
        for name, x in views.items():
            n = x.shape[-1] // self.patch
            x = x[..., : n * self.patch].unflatten(-1, (n, self.patch))   # batch, channel, n, patch
            x = x.transpose(1, 2).flatten(2)
            tokens.append(self.embed[name if name in self.embed else "dip"](x) + self.position[name])
        return self.encoder(torch.cat(tokens, dim=1))

    def forward(self, views, scalars):
        return self.head(self.tokens(views, scalars)[:, 0])

    def pretrained_parts(self):
        return [self.embed["global"], self.embed["dip"], self.encoder]

    def all_encoders(self):
        return [self.embed, self.position, self.scalars, self.encoder, self.cls]

    def unknown_to_kepler(self):
        return [self.embed["centroid"], self.scalars]


ARCHITECTURES = {"cnn": ExoNet, "transformer": ExoTransformer,
                 "transformer_large": partial(ExoTransformer, width=128, depth=6)}
