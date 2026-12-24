"""Do the highlights show what the model really uses? Needs the dataset from build_dataset.py.

    python scripts/check_explanations.py --limit 100

If they do, flattening the marked stretches should hurt the answer more than flattening as
many random ones, and keeping only them should preserve it better. Networks with random
weights should give unrelated highlights.
"""

import argparse

import numpy as np
import pandas as pd
import torch

from skia.config import CLASSES
from skia.dataset import load_examples, split_mask
from skia.explain import flatten, highlights
from skia.model import ARCHITECTURES
from skia.pipeline import load_model
from skia.train import Ensemble


def check(model, untrained, views, scalars, period_d, dur_d, rng, repeats=20) -> dict:
    h = highlights(model, views, scalars, period_d, dur_d)
    other = highlights(untrained, views, scalars, period_d, dur_d)
    used = np.unique(np.concatenate(list(h["owner"].values())))
    off = np.zeros((repeats, len(h["key"])), bool)
    for row in off:
        row[rng.choice(used, h["key"].sum(), replace=False)] = True
    off = np.concatenate([off, ~off])
    probs = model.predict(flatten(views, h["owner"], off), np.repeat(scalars[None], len(off), 0))[0]
    random = probs[:, CLASSES.index(h["class"])]
    return {"called": h["class"], "unchanged": h["probability"],
            "marked flattened": h["without_key"], "random flattened": random[:repeats].mean(),
            "only marked kept": h["only_key"], "only random kept": random[repeats:].mean(),
            "all flattened": h["all_flat"],
            "match with untrained": np.corrcoef(h["value"][used], other["value"][used])[0, 1]}


def main(args):
    torch.set_num_threads(1)
    views, scalars, table, splits = load_examples()
    rows = np.flatnonzero(split_mask(table, splits, "test") | split_mask(table, splits, "holdout"))
    rng = np.random.default_rng(0)
    rows = rng.permutation(rows)[:args.limit]
    model = load_model()
    torch.manual_seed(0)
    untrained = Ensemble(model.arch, [ARCHITECTURES[model.arch]().eval() for _ in model.models],
                         model.scaler, model.temperature)
    out = pd.DataFrame([
        check(model, untrained, {k: v[i] for k, v in views.items()}, scalars[i],
              table["used_period_d"][i], table["used_dur_d"][i], rng) for i in rows])
    print(out.groupby("called").mean().round(2).T.to_string())
    print(f"\nAll {len(out)} signals\n{out.drop(columns='called').mean().round(2).to_string()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--limit", type=int, default=100)
    main(parser.parse_args())
