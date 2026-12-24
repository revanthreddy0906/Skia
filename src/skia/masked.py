"""Self-supervised pretraining: hide parts of a signal and learn to fill them in.

No labels are used. To restore a hidden stretch of the odd dips from the even ones, or the bottom
of a dip from its walls, a network has to learn what dips, eclipses, spots and noise look like.
Only the network is kept afterwards. The part that draws the answer is thrown away.
"""

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import MODEL_DIR
from .model import ARCHITECTURES
from .train import Scaler, pick_device, to_tensors
from .views import SCALARS, VIEWS

HIDE_VIEW = 0.15      # chance that a whole view is hidden
HIDE_BLOCKS = 0.4     # share of the 9-bin blocks hidden in the other views
HIDE_SCALAR = 0.3
BLOCK = 9
MIN_SDE = 7.0


def hide(views: dict, scalars, generator: torch.Generator):
    """(corrupted views, corrupted scalars, what was hidden in each). Hidden values become 0."""
    n, device = len(scalars), scalars.device
    seen, masks = {}, {}
    for name, x in views.items():
        length = x.shape[-1]
        blocks = torch.rand(n, 1, length // BLOCK + 1, generator=generator) < HIDE_BLOCKS
        whole = torch.rand(n, 1, 1, generator=generator) < HIDE_VIEW
        mask = (blocks.repeat_interleave(BLOCK, -1)[..., :length] | whole).to(device)
        masks[name] = mask.expand_as(x)
        seen[name] = x.masked_fill(mask, 0.0)
    gone = (torch.rand(scalars.shape, generator=generator) < HIDE_SCALAR).to(device)
    return seen, scalars.masked_fill(gone, 0.0), masks, gone


class Restorer(nn.Module):
    """A classifier's encoders with a small decoder in place of its head."""

    def __init__(self, network):
        super().__init__()
        self.network = network
        n = network.n_features
        self.sizes = [c * length for c, length in VIEWS.values()]
        self.draw = nn.Sequential(nn.Linear(n, 256), nn.ReLU(),
                                  nn.Linear(256, sum(self.sizes) + len(SCALARS)))

    def forward(self, views, scalars):
        # Everything is drawn from the one vector that the classifier's head reads later.
        if hasattr(self.network, "features"):
            z = self.network.features(views, scalars)
        else:
            z = self.network.tokens(views, scalars)[:, 0]
        *drawn, numbers = self.draw(z).split([*self.sizes, len(SCALARS)], dim=1)
        return {name: d.unflatten(1, shape) for d, (name, shape) in zip(drawn, VIEWS.items())}, numbers


def restoration_loss(drawn, numbers, views, scalars, masks, gone):
    """Mean error over hidden values only, each view counting the same."""
    parts = [nn.functional.smooth_l1_loss(drawn[k][masks[k]], views[k][masks[k]]) for k in views]
    return torch.stack(parts).mean() + 0.5 * nn.functional.smooth_l1_loss(numbers[gone], scalars[gone])


def balanced_rows(sde, rng) -> np.ndarray:
    """One epoch: every signal above the detection gate, and as many weaker peaks at most.

    Most ordinary stars show nothing, and without this the network would mostly study noise.
    """
    strong = np.flatnonzero(sde >= MIN_SDE)
    weak = np.flatnonzero(~(sde >= MIN_SDE))
    if len(strong) and len(weak) > len(strong):
        weak = rng.choice(weak, len(strong), replace=False)
    return rng.permutation(np.r_[strong, weak])


def pretrain_unlabelled(arch, views, scalars, table, out: Path | None = None,
                        epochs=100, patience=8, batch=256, lr=1e-3, seed=0, log=print) -> dict:
    """Train on every star but 5%, stop when the error on those stops falling, and save.

    The scaler is fitted on the unlabelled signals, so nothing here depends on a label. The
    classifier has to use the same one, because its first layer has learned those units.
    """
    rng, device = np.random.default_rng(seed), pick_device()
    stars = np.unique(table["tic"])
    val = table["tic"].isin(rng.choice(stars, max(len(stars) // 20, 1), replace=False)).to_numpy()
    sde = table["sde"].to_numpy()
    scaler = Scaler.fit(scalars[~val])
    v, s = to_tensors(views, scaler(scalars), device)
    torch.manual_seed(seed)
    model = Restorer(ARCHITECTURES[arch]()).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    generator = torch.Generator().manual_seed(seed)
    train_rows, val_rows = np.flatnonzero(~val), np.flatnonzero(val)
    # The bar to clear: always answering with the average signal.
    average = {k: x[torch.as_tensor(train_rows, device=device)].mean(0, keepdim=True) for k, x in v.items()}

    def check():
        model.eval()
        fixed, total, plain = torch.Generator().manual_seed(1234), 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(val_rows), 512):
                rows = torch.as_tensor(val_rows[i:i + 512], device=device)
                x, numbers = {k: a[rows] for k, a in v.items()}, s[rows]
                seen, some, masks, gone = hide(x, numbers, fixed)
                total += float(restoration_loss(*model(seen, some), x, numbers, masks, gone)) * len(rows)
                guess = {k: a.expand_as(x[k]) for k, a in average.items()}
                plain += float(restoration_loss(guess, torch.zeros_like(numbers), x, numbers, masks, gone)) * len(rows)
        return total / len(val_rows), plain / len(val_rows)

    best, best_state, waited, epoch = np.inf, None, 0, 0
    for epoch in range(epochs):
        # Slow start, then a smooth fall: transformers in particular need both.
        now = lr * min((epoch + 1) / 5, 0.5 * (1 + np.cos(np.pi * epoch / epochs)) + 0.01)
        for group in optimiser.param_groups:
            group["lr"] = now
        model.train()
        order = train_rows[balanced_rows(sde[train_rows], rng)]
        for i in range(0, len(order), batch):
            rows = torch.as_tensor(order[i:i + batch], device=device)
            x = {k: a[rows] for k, a in v.items()}
            mirror = (torch.rand(len(rows), generator=generator) < 0.5).to(device)[:, None, None]
            x = {k: torch.where(mirror, a.flip(-1), a) for k, a in x.items()}
            seen, some, masks, gone = hide(x, s[rows], generator)
            loss = restoration_loss(*model(seen, some), x, s[rows], masks, gone)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        error, plain = check()
        if error < best:
            best, waited = error, 0
            best_state = copy.deepcopy(model.network.state_dict())
        else:
            waited += 1
        if epoch % 5 == 0 or waited >= patience:
            log(f"  epoch {epoch:3d}  error {error:.4f}  best {best:.4f}  average signal {plain:.4f}")
        if waited >= patience:
            break
    out = out or MODEL_DIR / f"unlabelled_{arch}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: x.cpu() for k, x in best_state.items()}, out)
    np.savez(out.with_suffix(".scaler.npz"), mean=scaler.mean, std=scaler.std)
    return {"path": out, "scaler": scaler, "error": best, "error_of_average_signal": plain, "epochs": epoch + 1,
            "signals": int((~val).sum()), "stars": int(len(stars))}
