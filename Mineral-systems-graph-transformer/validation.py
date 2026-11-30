"""Evaluate regional map rankings, held-out classification and paired deposit-level differences."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from settings import MODELS, SEED


def protocols(nodes, holdout):
    labels = nodes.label.to_numpy()
    idx = np.flatnonzero(labels >= 0)
    random_train, random_test = train_test_split(idx, test_size=0.2, stratify=labels[idx], random_state=SEED)
    held = nodes.group.iloc[idx].eq(str(holdout)).to_numpy(dtype=bool)
    splits = {"random": (random_train, random_test), "spatial": (idx[~held], idx[held])}
    for protocol, (train, test) in splits.items():
        if min(np.unique(labels[train]).size, np.unique(labels[test]).size) != 2:
            raise ValueError(f"Both classes are required in {protocol} training and test sets.")
    return splits


def success_curve(prob, labels):
    order = np.argsort(-prob, kind="mergesort")
    hits = labels[order] == 1
    return np.arange(len(prob) + 1) / len(prob), np.r_[0, np.cumsum(hits) / hits.sum()]


def percentile(prob):
    return (rankdata(prob, method="average") - 0.5) / len(prob)


def evaluate(prob, labels, train, test):
    x, y = success_curve(prob, labels)
    pos = test[labels[test] == 1]
    ranks = percentile(prob)
    return dict(success_rate_auc=np.trapz(y, x), test_roc_auc=roc_auc_score(labels[test], prob[test]),
                test_average_precision=average_precision_score(labels[test], prob[test]),
                heldout_positive_rank_score=ranks[pos].mean(), heldout_positive_top_decile=int((ranks[pos] >= 0.90).sum()),
                train_n=len(train), test_n=len(test), heldout_positive_n=len(pos))


def lodo(nodes, predict):
    labels = nodes.label.to_numpy()
    positives, negatives = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    rows = []
    for fold, held in enumerate(positives, 1):
        train = np.r_[positives[positives != held], negatives]
        prob = predict(train)
        rank = rankdata(-prob, method="average")[held]
        area = rank / len(prob)
        rows.append(dict(fold=fold, node_id=nodes.node_id.iat[held], rank=rank, probability=prob[held],
                         area_fraction=area, rank_score=1-area))
    return pd.DataFrame(rows)


def paired_stats(folds, draws=50000):
    if draws < 1:
        raise ValueError("Use at least one bootstrap draw.")
    scores = folds.pivot(index="fold", columns="model", values="rank_score")
    if scores.isna().any().any() or (folds.groupby("fold").node_id.nunique() != 1).any():
        raise ValueError("Each model must have the same held-out node per fold.")
    diffs = (scores[["full"]].to_numpy() - scores[list(MODELS[1:])].to_numpy())
    n, k = diffs.shape
    bootstrap = np.empty((draws, k)); rng = np.random.default_rng(SEED)
    chunk = max(1, min(512, 100000 // n))
    for start in range(0, draws, chunk):
        size = min(draws-start, chunk)
        bootstrap[start:start+size] = diffs[rng.integers(n, size=(size, n))].mean(axis=1)
    exact = n <= 18
    ns = (1 << n) if exact else draws
    rng = np.random.default_rng(SEED)
    observed = np.abs(diffs.sum(axis=0)); count = np.zeros(k, dtype=int)
    for start in range(0, ns, chunk):
        size = min(ns-start, chunk)
        if exact:
            signs = 2*((np.arange(start, start+size)[:, None] >> np.arange(n)) & 1)-1
        else:
            signs = 2*rng.integers(2, size=(size, n))-1
        count += (np.abs(signs @ diffs) >= observed - 1e-12*np.maximum(1, np.abs(diffs).sum(axis=0))).sum(axis=0)
    lo, hi = np.percentile(bootstrap, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(comparator=MODELS[1:], difference=diffs.mean(axis=0), ci_low=lo, ci_high=hi,
                             p_two_sided_unadjusted=count/ns if exact else (count+1)/(ns+1),
                             test="exact_sign_flip" if exact else "monte_carlo_sign_flip"))
