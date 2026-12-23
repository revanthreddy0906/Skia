"""Gradient-boosted trees on the scalars only: the honest bar for the networks to beat."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from .config import CLASSES
from .views import SCALARS


def train_trees(scalars, y, train_mask, seed=0):
    # Missing scalars stay missing: these trees handle that natively.
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
        class_weight="balanced", early_stopping=False, random_state=seed)
    return model.fit(scalars[train_mask], y[train_mask])


def tree_probs(model, scalars):
    """Probabilities for all four classes, even if training lacked one."""
    out = np.zeros((len(scalars), len(CLASSES)))
    out[:, model.classes_] = model.predict_proba(scalars)
    return out


def importance(model, scalars, y, seed=0) -> dict:
    """How much macro-F1 drops when each number is shuffled."""
    r = permutation_importance(model, scalars, y, scoring="f1_macro", n_repeats=10, random_state=seed)
    order = np.argsort(-r.importances_mean)
    return {SCALARS[i]: round(float(r.importances_mean[i]), 4) for i in order}
