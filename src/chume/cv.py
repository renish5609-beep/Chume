from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def availability_code(df: pd.DataFrame, targets: list[str]) -> np.ndarray:
    bits = np.stack([df[t].notna().values.astype(int) for t in targets], axis=1)
    return (bits * (2 ** np.arange(len(targets)))).sum(axis=1)


def _stratified_group_kfold(strat: np.ndarray, groups: np.ndarray, n_splits: int, seed: int):
    """Version-independent StratifiedGroupKFold(shuffle=True) test-fold generator.

    Vendored from scikit-learn 1.9.1 (BSD-3) ``StratifiedGroupKFold._iter_test_indices`` /
    ``_find_best_fold``, itself based on a Kaggle kernel by Jakub Wasikowski (Apache 2.0).
    Kept local so fold assignments do not change with the installed scikit-learn version
    (Kaggle's image produced different folds). Uses numpy's legacy RandomState, which is
    stable across numpy versions.
    """
    rng = np.random.RandomState(seed)
    y = np.asarray(strat).ravel()
    _, y_inv, y_cnt = np.unique(y, return_inverse=True, return_counts=True)
    if np.all(n_splits > y_cnt):
        raise ValueError("n_splits greater than the number of members in each class")
    n_classes = len(y_cnt)
    _, groups_inv, groups_cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    groups_inv = np.asarray(groups_inv).ravel()
    if n_splits > len(groups_cnt):
        raise ValueError("n_splits greater than the number of groups")
    y_counts_per_group = np.zeros((len(groups_cnt), n_classes))
    for class_idx, group_idx in zip(np.asarray(y_inv).ravel(), groups_inv):
        y_counts_per_group[group_idx, class_idx] += 1
    y_counts_per_fold = np.zeros((n_splits, n_classes))
    groups_per_fold: dict[int, set] = {i: set() for i in range(n_splits)}
    perm = np.arange(len(groups_cnt))
    rng.shuffle(perm)
    y_counts_per_group = y_counts_per_group[perm]
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(perm.size)
    groups_inv = inv_perm[groups_inv]
    for group_idx in np.argsort(-np.std(y_counts_per_group, axis=1), kind="stable"):
        g = y_counts_per_group[group_idx]
        best, min_eval, min_n = None, np.inf, np.inf
        for i in range(n_splits):
            y_counts_per_fold[i] += g
            ev = float(np.mean(np.std(y_counts_per_fold / y_cnt.reshape(1, -1), axis=0)))
            y_counts_per_fold[i] -= g
            n_i = np.sum(y_counts_per_fold[i])
            if ev < min_eval or (np.isclose(ev, min_eval) and n_i < min_n):
                best, min_eval, min_n = i, ev, n_i
        y_counts_per_fold[best] += g
        groups_per_fold[best].add(group_idx)
    for i in range(n_splits):
        test = [idx for idx, gi in enumerate(groups_inv) if gi in groups_per_fold[i]]
        yield None, np.asarray(test, dtype=int)


def make_folds(
    df: pd.DataFrame, site_col: str, targets: list[str], n_folds: int = 5, seed: int = 42
) -> np.ndarray:
    groups = df[site_col].astype(str).values
    strat = availability_code(df, targets)
    counts = pd.Series(strat).value_counts()
    strat = np.where(pd.Series(strat).map(counts).values < n_folds, -1, strat)
    folds = np.full(len(df), -1, dtype=int)
    try:
        splits = list(_stratified_group_kfold(strat, groups, n_folds, seed))
    except ValueError:
        rng = np.random.RandomState(seed)
        uniq = np.unique(groups)
        perm = {g: i for i, g in enumerate(rng.permutation(uniq))}
        splits = GroupKFold(n_splits=n_folds).split(df, groups=[perm[g] for g in groups])
    for k, (_, va) in enumerate(splits):
        folds[va] = k
    assert (folds >= 0).all()
    return folds


def check_group_integrity(folds: np.ndarray, groups: np.ndarray) -> None:
    g = pd.DataFrame({"f": folds, "g": groups})
    n = g.groupby("g")["f"].nunique()
    bad = n[n > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} sites appear in more than one fold")
