"""Train source and transport proxy GCNs on geological targets and a spatial graph."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from settings import SEED, reset_seed


@dataclass
class FeaturePreprocessInfo:
    columns: list[str]
    missing_count_before_fill: dict[str, int]
    fill_values: dict[str, float]
    mean: dict[str, float]
    std: dict[str, float]


def clean_and_standardize_features(
    df: pd.DataFrame,
    columns: list[str],
) -> tuple[np.ndarray, FeaturePreprocessInfo]:
    raw = df[columns].apply(pd.to_numeric, errors="coerce")
    raw = raw.replace(-9999, np.nan)
    missing_count = raw.isna().sum().astype(int).to_dict()

    fill_values: dict[str, float] = {}
    filled = raw.copy()
    for col in columns:
        median_value = filled[col].median(skipna=True)
        if pd.isna(median_value):
            median_value = 0.0
        fill_values[col] = float(median_value)
        filled[col] = filled[col].fillna(median_value)

    mean = filled.mean(axis=0)
    std = filled.std(axis=0, ddof=0).replace(0, 1.0)
    standardized = (filled - mean) / std

    info = FeaturePreprocessInfo(
        columns=columns,
        missing_count_before_fill=missing_count,
        fill_values={col: float(fill_values[col]) for col in columns},
        mean={col: float(mean[col]) for col in columns},
        std={col: float(std[col]) for col in columns},
    )
    return standardized.to_numpy(dtype=np.float32), info


def make_balanced_split(
    df: pd.DataFrame,
    label_column: str,
    positive_value: float,
    negative_value: float,
    train_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    values = pd.to_numeric(df[label_column], errors="coerce").to_numpy(dtype=float)
    pos_idx = np.where(np.isclose(values, positive_value, atol=1e-8))[0]
    exact_neg_idx = np.where(np.isclose(values, negative_value, atol=1e-8))[0]

    if pos_idx.size == 0:
        raise ValueError('Proxy targets require both positive and background candidates.')

    non_positive_idx = np.where(
        np.isfinite(values) & (~np.isclose(values, positive_value, atol=1e-8))
    )[0]
    if non_positive_idx.size == 0:
        raise ValueError('Proxy targets require both positive and background candidates.')

    sample_count = int(min(pos_idx.size, non_positive_idx.size))
    if exact_neg_idx.size >= sample_count:
        neg_pool = exact_neg_idx.copy()
        negative_rule = "exact_zero"
    else:
        order = np.argsort(values[non_positive_idx], kind="mergesort")
        neg_pool = non_positive_idx[order[:sample_count]]
        negative_rule = "lowest_weights"

    rng = np.random.default_rng(seed)
    pos_sample = rng.choice(pos_idx, size=sample_count, replace=False)
    neg_sample = rng.choice(neg_pool, size=sample_count, replace=False)

    selected = np.concatenate([pos_sample, neg_sample])
    y_selected = np.concatenate([
        np.ones(sample_count, dtype=np.int64),
        np.zeros(sample_count, dtype=np.int64),
    ])

    train_idx, test_idx, y_train, y_test = train_test_split(
        selected,
        y_selected,
        train_size=train_ratio,
        random_state=seed,
        stratify=y_selected,
        shuffle=True,
    )

    labels = np.full(len(df), -1, dtype=np.int64)
    labels[train_idx] = y_train
    labels[test_idx] = y_test

    split_info = {
        "label_column": label_column,
        "positive_value": positive_value,
        "negative_value": negative_value,
        "available_positive_count": int(pos_idx.size),
        "available_exact_zero_negative_count": int(exact_neg_idx.size),
        "available_non_positive_count": int(non_positive_idx.size),
        "negative_sample_rule": negative_rule,
        "negative_weight_min": float(np.nanmin(values[neg_sample])),
        "negative_weight_max": float(np.nanmax(values[neg_sample])),
        "negative_weight_mean": float(np.nanmean(values[neg_sample])),
        "used_positive_count": sample_count,
        "used_negative_count": sample_count,
        "train_count": int(train_idx.size),
        "test_count": int(test_idx.size),
        "train_positive_count": int((labels[train_idx] == 1).sum()),
        "train_negative_count": int((labels[train_idx] == 0).sum()),
        "test_positive_count": int((labels[test_idx] == 1).sum()),
        "test_negative_count": int((labels[test_idx] == 0).sum()),
    }
    return labels, train_idx, test_idx, split_info


class GCNClassifier(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim, normalize=True)
        self.conv2 = GCNConv(hidden_dim, hidden_dim, normalize=True)
        self.classifier = nn.Linear(hidden_dim, 2)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        h = self.conv1(x, edge_index, edge_weight=edge_weight)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index, edge_weight=edge_weight)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


class GCNMaskedAutoEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder1 = GCNConv(input_dim, hidden_dim, normalize=True)
        self.encoder2 = GCNConv(hidden_dim, latent_dim, normalize=True)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        h = self.encoder1(x, edge_index, edge_weight=edge_weight)
        h = F.relu(h)
        z = self.encoder2(h, edge_index, edge_weight=edge_weight)
        z = F.relu(z)
        return self.decoder(z)


def evaluate_classifier(
    logits: torch.Tensor,
    labels: torch.Tensor,
    indices: torch.Tensor,
) -> dict[str, float]:
    y_true = labels[indices].detach().cpu().numpy()
    prob = torch.softmax(logits[indices], dim=1)[:, 1].detach().cpu().numpy()
    y_pred = (prob >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        metrics["auc"] = float(roc_auc_score(y_true, prob))
    else:
        metrics["auc"] = float("nan")
    return metrics


def train_supervised_proxy(
    name: str,
    x_np: np.ndarray,
    labels_np: np.ndarray,
    train_idx_np: np.ndarray,
    test_idx_np: np.ndarray,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> tuple[np.ndarray, dict[str, object], pd.DataFrame, GCNClassifier]:
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    labels = torch.tensor(labels_np, dtype=torch.long, device=device)
    train_idx = torch.tensor(train_idx_np, dtype=torch.long, device=device)
    test_idx = torch.tensor(test_idx_np, dtype=torch.long, device=device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    model = GCNClassifier(x.shape[1], args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_auc = -np.inf
    best_loss = np.inf
    history_records = []

    for epoch in range(1, args.supervised_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index, edge_weight)
        loss = F.cross_entropy(logits[train_idx], labels[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits_eval = model(x, edge_index, edge_weight)
            train_metrics = evaluate_classifier(logits_eval, labels, train_idx)
            test_metrics = evaluate_classifier(logits_eval, labels, test_idx)

        record = {
            "epoch": epoch,
            "loss": float(loss.item()),
            "train_auc": train_metrics["auc"],
            "train_accuracy": train_metrics["accuracy"],
            "test_auc": test_metrics["auc"],
            "test_accuracy": test_metrics["accuracy"],
            "test_f1": test_metrics["f1"],
        }
        history_records.append(record)

        current_auc = test_metrics["auc"]
        current_loss = float(loss.item())
        auc_is_better = np.isfinite(current_auc) and current_auc > best_auc
        loss_is_better = (not np.isfinite(current_auc)) and current_loss < best_loss
        if auc_is_better or loss_is_better:
            best_auc = current_auc if np.isfinite(current_auc) else best_auc
            best_loss = current_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, edge_weight)
        probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        train_metrics = evaluate_classifier(logits, labels, train_idx)
        test_metrics = evaluate_classifier(logits, labels, test_idx)

    history = pd.DataFrame.from_records(history_records)
    history.to_csv(output_dir / f"{name}_training_history.csv", index=False, encoding="utf-8-sig")
    torch.save(model.state_dict(), output_dir / f"{name}_gcn_classifier.pt")

    metrics: dict[str, object] = {
        "name": name,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "best_test_auc": float(best_auc) if np.isfinite(best_auc) else None,
        "best_loss": float(best_loss),
    }
    return probabilities, metrics, history, model


def permutation_importance(
    model: GCNClassifier,
    x_np: np.ndarray,
    labels_np: np.ndarray,
    test_idx_np: np.ndarray,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    feature_names: list[str],
    repeats: int,
    seed: int,
    device: torch.device,
) -> pd.DataFrame:
    if repeats <= 0:
        return pd.DataFrame(columns=["feature", "baseline_auc", "mean_auc_after_permutation", "auc_drop"])

    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    labels = torch.tensor(labels_np, dtype=torch.long, device=device)
    test_idx = torch.tensor(test_idx_np, dtype=torch.long, device=device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    model.eval()
    with torch.no_grad():
        baseline_logits = model(x, edge_index, edge_weight)
        baseline_metrics = evaluate_classifier(baseline_logits, labels, test_idx)
    baseline_auc = baseline_metrics["auc"]

    rng = np.random.default_rng(seed)
    records = []
    for col_idx, feature in enumerate(feature_names):
        auc_values = []
        for _ in range(repeats):
            x_perm = x_np.copy()
            x_perm[:, col_idx] = rng.permutation(x_perm[:, col_idx])
            x_perm_t = torch.tensor(x_perm, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits = model(x_perm_t, edge_index, edge_weight)
                metrics = evaluate_classifier(logits, labels, test_idx)
            auc_values.append(metrics["auc"])

        mean_auc = float(np.nanmean(auc_values))
        records.append(
            {
                "feature": feature,
                "baseline_auc": baseline_auc,
                "mean_auc_after_permutation": mean_auc,
                "auc_drop": float(baseline_auc - mean_auc) if np.isfinite(baseline_auc) else np.nan,
            }
        )
    return pd.DataFrame.from_records(records).sort_values("auc_drop", ascending=False)


def train_deposition_proxy(
    x_np: np.ndarray,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)
    model = GCNMaskedAutoEncoder(x.shape[1], args.hidden_dim, args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history_records = []

    for epoch in range(1, args.deposition_epochs + 1):
        model.train()
        optimizer.zero_grad()
        mask = torch.rand_like(x) < args.mask_rate
        if not bool(mask.any()):
            mask[0, 0] = True
        x_masked = x.clone()
        x_masked[mask] = 0.0
        recon = model(x_masked, edge_index, edge_weight)
        loss = F.mse_loss(recon[mask], x[mask])
        loss.backward()
        optimizer.step()
        history_records.append({"epoch": epoch, "masked_mse_loss": float(loss.item())})

    model.eval()
    with torch.no_grad():
        recon = model(x, edge_index, edge_weight)
        squared_error = (recon - x) ** 2
        node_error = squared_error.mean(dim=1).detach().cpu().numpy()
        feature_error = squared_error.mean(dim=0).detach().cpu().numpy()

    q_low = float(np.quantile(node_error, 0.01))
    q_high = float(np.quantile(node_error, 0.99))
    if q_high <= q_low:
        q_low = float(node_error.min())
        q_high = float(node_error.max())
    if q_high <= q_low:
        deposition_proxy = np.zeros_like(node_error, dtype=np.float32)
    else:
        deposition_proxy = np.clip((node_error - q_low) / (q_high - q_low), 0.0, 1.0).astype(np.float32)

    history = pd.DataFrame.from_records(history_records)
    history.to_csv(output_dir / "deposition_training_history.csv", index=False, encoding="utf-8-sig")
    torch.save(model.state_dict(), output_dir / "deposition_gcn_masked_autoencoder.pt")

    feature_error_df = pd.DataFrame(
        {
            "feature": args.geochemistry,
            "mean_reconstruction_mse": feature_error,
        }
    ).sort_values("mean_reconstruction_mse", ascending=False)
    feature_error_df.to_csv(
        output_dir / "deposition_feature_reconstruction_error.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return node_error, deposition_proxy, history, feature_error_df


def fit_proxies(raw, cfg, edges, device, output, epochs, diagnostics):
    run = argparse.Namespace(hidden_dim=64, latent_dim=32, dropout=0.35, supervised_epochs=epochs,
                             deposition_epochs=epochs, lr=0.001, weight_decay=0.0005, mask_rate=0.25,
                             geochemistry=cfg["geochemistry"])
    def directed(table):
        a, b = table[["source", "target"]].to_numpy(np.int64).T
        w = table.weight.to_numpy(np.float32)
        return (torch.from_numpy(np.stack([np.r_[a, b], np.r_[b, a]])), torch.from_numpy(np.r_[w, w]))
    index, weights = directed(edges["spatial"])
    values = {}
    for name, spec in cfg["proxy_training"].items():
        reset_seed()
        x, _ = clean_and_standardize_features(raw, spec["features"])
        labels, train, test, _ = make_balanced_split(raw, spec["target"], 1.0, 0.0, 0.8, SEED)
        values[name], _, _, model = train_supervised_proxy(name, x, labels, train, test, index, weights, run, device, output)
        split = pd.DataFrame({"row_index": np.r_[train, test], "split": ["train"]*len(train) + ["test"]*len(test),
                              "target": labels[np.r_[train, test]]})
        split.to_csv(output / f"{name}_proxy_split.csv", index=False)
        if diagnostics:
            permutation_importance(model, x, labels, test, index, weights, spec["features"], 5, SEED, device).to_csv(
                output / f"{name}_permutation.csv", index=False)
    if diagnostics:
        reset_seed()
        x, _ = clean_and_standardize_features(raw, run.geochemistry)
        err, diagnostic, _, _ = train_deposition_proxy(x, *directed(edges["deposition"]), run, device, output)
        pd.DataFrame({"reconstruction_error": err, "diagnostic_score": diagnostic}).to_csv(
            output / "deposition_diagnostic.csv", index=False)
    return values
