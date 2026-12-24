"""Train the networks: Kepler pretraining, TESS fine-tuning, ensemble and calibration."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from .config import CLASSES, MODEL_DIR
from .model import ARCHITECTURES
from .views import N_GLOBAL, N_LOCAL, SCALARS, VIEWS, scale_view

KEPLER_FILE = "hf://datasets/bingbangboom/exoplanet-transit-detection/train.parquet"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Scaler:
    """Standardise the scalars using the TRAINING rows only. Missing values become 0."""

    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean, "float32"), np.asarray(std, "float32")

    @classmethod
    def fit(cls, x):
        with np.errstate(all="ignore"):
            mean, std = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        return cls(np.nan_to_num(mean), np.where(std > 1e-6, std, 1.0))

    def __call__(self, x):
        return np.clip(np.nan_to_num((x - self.mean) / self.std), -5, 5).astype("float32")


def augment(views: dict, generator: torch.Generator, view_dropout=0.1) -> dict:
    """Mirror in time, add noise, shift by a bin, and sometimes hide a view."""
    some = next(iter(views.values()))
    n, device = len(some), some.device

    def coin(p):
        return (torch.rand(n, generator=generator) < p).to(device)[:, None, None]

    mirror, shift = coin(0.5), int(torch.randint(-1, 2, (1,), generator=generator))
    size = (torch.rand(n, generator=generator) * 0.08).to(device)[:, None, None]
    out = {}
    for name, x in views.items():
        x = torch.where(mirror, x.flip(-1), x).roll(shift, -1)
        noise = torch.randn(x.shape, generator=generator).to(device)
        x = x + noise * size * (x != 0).any(-1, keepdim=True)  # leave hidden views at zero
        if name in ("secondary", "centroid"):
            x = torch.where(coin(view_dropout), torch.zeros_like(x), x)
        out[name] = x
    return out


def macro_pr_auc(y, probs) -> float:
    scores = [average_precision_score(y == k, probs[:, k]) for k in range(probs.shape[1])
              if 0 < (y == k).sum() < len(y)]
    return float(np.mean(scores)) if scores else 0.0


def to_tensors(views, scalars, device):
    return ({k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in views.items()},
            torch.as_tensor(scalars, dtype=torch.float32, device=device))


@torch.no_grad()
def predict_logits(model, views, scalars, batch=512):
    model.eval()
    out = [model({k: v[i:i + batch] for k, v in views.items()}, scalars[i:i + batch]).cpu()
           for i in range(0, len(scalars), batch)]
    return torch.cat(out)


def parameters_of(parts) -> list:
    return [p for part in parts for p in ([part] if isinstance(part, nn.Parameter) else part.parameters())]


def fit(model, train, val, *, lr, lr_pretrained=None, freeze_epochs=0, epochs=100, patience=10,
        batch=64, seed=0, log=print, parts=None):
    """Train with early stopping on validation macro PR-AUC. Returns the best model.

    `train` and `val` are (views, scaled scalars, labels) in numpy. `parts` are the pretrained
    parts of the model, trained at `lr_pretrained` once `freeze_epochs` have passed.
    """
    device = pick_device()
    model = model.to(device)
    (tv, ts), ty = to_tensors(train[0], train[1], device), torch.as_tensor(train[2], device=device)
    vv, vs = to_tensors(val[0], val[1], device)
    counts = np.bincount(train[2], minlength=len(CLASSES))
    # Square root of the usual inverse-frequency weight: full weighting makes a handful of
    # blends shout over everything else. Absent classes (in Kepler, say) get weight 0.
    weight = np.where(counts > 0, np.sqrt(counts.sum() / np.maximum(counts, 1)), 0)
    weight = torch.as_tensor(weight / weight[counts > 0].mean(), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)

    old = parameters_of(model.pretrained_parts() if parts is None else parts)
    old_ids = {id(p) for p in old}
    # Everything else, so that no branch can be left out of training by accident.
    new = [p for p in model.parameters() if id(p) not in old_ids]
    optimiser = torch.optim.AdamW([{"params": old, "lr": lr_pretrained or lr},
                                   {"params": new, "lr": lr}], weight_decay=1e-3)
    generator = torch.Generator().manual_seed(seed)
    best, best_score, waited = copy.deepcopy(model.state_dict()), -1.0, 0
    for epoch in range(epochs):
        for p in old:
            p.requires_grad = epoch >= freeze_epochs
        model.train()
        order, total = torch.randperm(len(ty), generator=generator), 0.0
        for i in range(0, len(order), batch):
            rows = order[i:i + batch].to(device)
            logits = model(augment({k: v[rows] for k, v in tv.items()}, generator), ts[rows])
            loss = loss_fn(logits, ty[rows])
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total += float(loss.detach()) * len(rows)
        score = macro_pr_auc(val[2], predict_logits(model, vv, vs).softmax(1).numpy())
        if score > best_score:
            best, best_score, waited = copy.deepcopy(model.state_dict()), score, 0
        else:
            waited += 1
        if epoch % 5 == 0 or waited >= patience:
            log(f"  epoch {epoch:3d}  loss {total / len(ty):.3f}  val macro PR-AUC {score:.3f}"
                f"  best {best_score:.3f}")
        if waited >= patience and epoch >= freeze_epochs + patience:
            break
    model.load_state_dict(best)
    return model, best_score


def fit_temperature(logits: torch.Tensor, y) -> float:
    """One number that softens (or sharpens) every probability, chosen on validation data."""
    y = torch.as_tensor(y)
    grid = torch.logspace(-0.7, 0.7, 141)
    losses = [float(nn.functional.cross_entropy(logits / t, y)) for t in grid]
    return float(grid[int(np.argmin(losses))])


# ---------------------------------------------------------------- Kepler pretraining

def load_kepler(path: str = KEPLER_FILE):
    """Global and local views for Kepler signals, with labels from the Robovetter flags.

    Kepler rows ONLY. The same file has TESS stars, and some would be in our test set.
    The heavy raw-flux column is never read.
    """
    flags = ["fp_flag_not_transit", "fp_flag_stellar", "fp_flag_centroid", "fp_flag_ephemeris"]
    columns = ["star_id", "mission", "disposition", "has_transit_params", "flux_global",
               "flux_local", *flags]
    df = pd.read_parquet(path, columns=columns, filters=[("mission", "==", "kepler")])
    df = df[df["has_transit_params"].astype(bool)].reset_index(drop=True)
    f = df[flags].fillna(0).astype(bool)
    fp = df["disposition"] == "FALSE_POSITIVE"
    # Priority: blend, then eclipse, then other, as in the research report.
    label = np.select(
        [(df["disposition"] == "PLANET") & ~f.any(axis=1),
         fp & (f["fp_flag_centroid"] | f["fp_flag_ephemeris"]),
         fp & f["fp_flag_stellar"], fp & f["fp_flag_not_transit"]],
        [0, 2, 1, 3], default=-1)
    views = {
        "global": np.stack([_kepler_view(b, N_GLOBAL) for b in df["flux_global"]]),
        "local": np.stack([_kepler_view(b, N_LOCAL) for b in df["flux_local"]]),
    }
    ok = (label >= 0) & np.any(views["local"] != 0, axis=(1, 2))
    n = int(ok.sum())
    views = {k: v[ok] for k, v in views.items()}
    for name, shape in VIEWS.items():  # what Kepler rows lack stays at zero
        views.setdefault(name, np.zeros((n, *shape), "float32"))
    views = {name: views[name] for name in VIEWS}
    return views, label[ok].astype("int64"), df.loc[ok, "star_id"].to_numpy()


def _kepler_view(raw: bytes, n: int) -> np.ndarray:
    x = np.frombuffer(raw, dtype="float32")
    if len(x) != n or not np.isfinite(x).all() or np.ptp(x) == 0:
        return np.zeros((1, n), "float32")
    return scale_view(x)[None].astype("float32")


def pretrain(arch="cnn", path=KEPLER_FILE, out: Path | None = None, seed=0, epochs=60, log=print,
             start: Path | None = None, kepler=None):
    """Learn from labelled Kepler signals. `start` is a network pretrained without labels.

    Kepler rows have no centroid view and no numbers, so the parts that read those are put back
    to what they were in `start`.
    """
    views, y, stars = kepler or load_kepler(path)
    log(f"Kepler signals: {dict(zip(CLASSES, np.bincount(y, minlength=4).tolist()))}")
    rng = np.random.default_rng(seed)
    unique = np.unique(stars)
    val = np.isin(stars, rng.choice(unique, int(0.15 * len(unique)), replace=False))
    scalars = np.zeros((len(y), len(SCALARS)), "float32")

    def part(mask):
        return {k: v[mask] for k, v in views.items()}, scalars[mask], y[mask]

    torch.manual_seed(seed)
    model = ARCHITECTURES[arch]()
    if start:
        load_pretrained(model, start, model.all_encoders())
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model, score = fit(model, part(~val), part(val), lr=3e-4 if start else 1e-3, epochs=epochs,
                       seed=seed, log=log)
    if start:
        blind = _names(model, model.unknown_to_kepler())
        model.load_state_dict({k: before[k] if k in blind else v for k, v in model.state_dict().items()})
    out = out or MODEL_DIR / f"kepler_{arch}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out)
    log(f"Kepler validation macro PR-AUC {score:.3f}, saved {out}")
    return out


def _names(model, parts) -> set[str]:
    kept = {id(p) for p in parameters_of(parts)}
    return {k for k, v in model.state_dict(keep_vars=True).items() if id(v) in kept}


def load_pretrained(model, path: Path, parts=None):
    """Copy only the pretrained parts (the shared encoders by default). The rest starts fresh."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    kept = _names(model, model.pretrained_parts() if parts is None else parts)
    model.load_state_dict({k: state[k] if k in kept else v for k, v in model.state_dict().items()})
    return model


# ---------------------------------------------------------------- ensemble

class Ensemble:
    """Several networks with averaged logits, one temperature, and the scalar scaler."""

    def __init__(self, arch, models, scaler, temperature=1.0, hidden=(), info=None):
        self.arch, self.models, self.scaler = arch, models, scaler
        self.temperature, self.hidden, self.info = temperature, tuple(hidden), info or {}

    def member_logits(self, views, scalars) -> torch.Tensor:
        views = {k: np.zeros_like(v) if k in self.hidden else v for k, v in views.items()}
        device = next(self.models[0].parameters()).device
        v, s = to_tensors(views, self.scaler(hide_scalars(scalars, self.hidden)), device)
        return torch.stack([predict_logits(m, v, s) for m in self.models])

    def predict(self, views, scalars, calibrated=True):
        """(probabilities, spread between networks). Shapes (n, 4) and (n, 4)."""
        logits = self.member_logits(views, scalars)
        t = self.temperature if calibrated else 1.0
        members = (logits / t).softmax(-1)
        return (logits.mean(0) / t).softmax(-1).numpy(), members.std(0, unbiased=False).numpy()

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "arch": self.arch, "temperature": self.temperature, "hidden": list(self.hidden),
            "mean": torch.as_tensor(self.scaler.mean), "std": torch.as_tensor(self.scaler.std),
            "scalars": list(SCALARS), "classes": list(CLASSES), "info": self.info,
            "states": [{k: v.cpu() for k, v in m.state_dict().items()} for m in self.models],
        }, path)

    @classmethod
    def load(cls, path: Path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(d["scalars"]) != SCALARS or tuple(d["classes"]) != CLASSES:
            raise ValueError("This checkpoint was trained with different inputs. Train it again.")
        models = []
        for state in d["states"]:
            model = ARCHITECTURES[d["arch"]]()
            model.load_state_dict(state)
            models.append(model.eval())
        return cls(d["arch"], models, Scaler(d["mean"].numpy(), d["std"].numpy()),
                   d["temperature"], d["hidden"], d["info"])


# Scalars that carry the same evidence as a view, so an ablation removes both.
VIEW_SCALARS = {"centroid": ("centroid_offset_px", "centroid_sigma"),
                "secondary": ("secondary_ratio", "secondary_sigma")}


def hide_scalars(scalars, hidden):
    out = np.array(scalars, dtype="float32")
    for view in hidden:
        for name in VIEW_SCALARS.get(view, ()):
            out[:, SCALARS.index(name)] = np.nan
    return out


def train_ensemble(views, scalars, y, train_mask, val_mask, arch="cnn", pretrained=None,
                   seeds=5, hidden=(), epochs=100, log=print, unlabelled=False,
                   lr_pretrained=5e-5, scaler=None) -> Ensemble:
    """`unlabelled` says that `pretrained` has seen unlabelled TESS signals, so that every part
    except the head is copied from it. It then needs the `scaler` it was pretrained with.
    Otherwise only the shared encoders are copied."""
    if unlabelled and scaler is None:
        raise ValueError("Pass the scaler that the network was pretrained with")
    views = {k: np.zeros_like(v) if k in hidden else v for k, v in views.items()}
    scalars = hide_scalars(scalars, hidden)
    scaler = scaler or Scaler.fit(scalars[train_mask])

    def part(mask):
        return {k: v[mask] for k, v in views.items()}, scaler(scalars[mask]), y[mask]

    models, scores = [], []
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = ARCHITECTURES[arch]()
        parts = model.all_encoders() if unlabelled else model.pretrained_parts()
        if pretrained:
            load_pretrained(model, pretrained, parts)
        log(f"{arch}, network {seed + 1} of {seeds}")
        model, score = fit(
            model, part(train_mask), part(val_mask), lr=5e-4, seed=seed, epochs=epochs, log=log,
            lr_pretrained=lr_pretrained if pretrained else None,
            freeze_epochs=5 if pretrained else 0, parts=parts)
        models.append(model)
        scores.append(score)
    ensemble = Ensemble(arch, models, scaler, hidden=hidden,
                        info={"val_macro_pr_auc": scores, "pretrained": bool(pretrained)})
    logits = ensemble.member_logits({k: v[val_mask] for k, v in views.items()}, scalars[val_mask])
    ensemble.temperature = fit_temperature(logits.mean(0), y[val_mask])
    return ensemble
