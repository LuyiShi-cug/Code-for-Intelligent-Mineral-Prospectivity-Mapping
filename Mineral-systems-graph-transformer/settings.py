"""Define shared experiment settings and read a user-supplied node schema."""

import argparse
import json
import random

import numpy as np
import pandas as pd
import torch

SEED = 20260708
VIEWS = ("source", "transport", "deposition")
MODELS = ("full", "unified", "random_edges", "random_forest")
ABLATIONS = ("no_transformer", "no_pretraining", "no_reconstruction", "no_attention", "linear_encoder")
ROLES = ("node_id", "x", "y", "unit", "fault", "label", "group")


def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def training_settings(pretrain_epochs, head_epochs):
    return argparse.Namespace(lr_pretrain=0.001, lr_finetune=0.0005, weight_decay=0.0001,
                              mask_rate=0.30, lambda_contrast=0.1, contrast_edges_per_graph=12000,
                              temperature=0.2, pretrain_epochs=pretrain_epochs,
                              finetune_epochs=head_epochs, mlp_hidden_dim=32, dropout=0.2)


def read_nodes(path, config_path):
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    df = pd.read_csv(path, dtype="string").reset_index(drop=True)
    columns = cfg["columns"]
    if set(columns) != set(ROLES) or len(set(columns.values())) != len(ROLES):
        raise ValueError("Map the seven distinct structural columns listed in the README.")
    chem = cfg["geochemistry"]
    if not isinstance(chem, list) or len(chem) < 2 or len(chem) != len(set(chem)):
        raise ValueError("Provide an ordered list of distinct CLR geochemistry columns.")
    if ("proxy_columns" in cfg) == ("proxy_training" in cfg):
        raise ValueError("Supply either proxy_columns or proxy_training.")
    proxies = cfg.get("proxy_columns", cfg.get("proxy_training"))
    if set(proxies) != set(VIEWS[:2]):
        raise ValueError("Specify both source and transport proxies.")
    selected = set(chem)
    if "proxy_columns" in cfg:
        if len(set(proxies.values())) != 2 or set(proxies.values()) & selected:
            raise ValueError("Proxy columns must be distinct from each other and from the CLR variables.")
        selected.update(proxies.values())
    else:
        targets = {v["target"] for v in proxies.values()}
        for v in proxies.values():
            features = v["features"]
            if not isinstance(features, list) or not features or len(features) != len(set(features)) or set(features) & targets:
                raise ValueError("Provide distinct proxy predictors, separate from the geological targets.")
            selected.update(features)
        if targets & set(chem) or len(targets) != 2:
            raise ValueError("Source and transport targets must be distinct geological variables.")
        selected.update(targets)
    if selected & set(columns.values()):
        raise ValueError("Predictors and geological proxy targets must be separate from structural columns and deposit labels.")
    required = selected | set(columns.values())
    if required - set(df):
        raise ValueError(f"Missing input columns: {sorted(required - set(df))}")
    nodes = df[[columns[k] for k in ROLES]].copy()
    nodes.columns = ROLES
    if nodes.node_id.isna().any() or nodes.node_id.duplicated().any():
        raise ValueError("Node IDs must be nonempty and unique.")
    for k in ("x", "y"):
        nodes[k] = pd.to_numeric(nodes[k], errors="raise").astype(float)
    if not np.isfinite(nodes[["x", "y"]]).all().all():
        raise ValueError("Provide finite projected coordinates in metres.")
    labels = pd.to_numeric(nodes.label, errors="raise").astype(float).fillna(-1)
    labels = labels.replace(2, -1)
    if not labels.isin([-1, 0, 1]).all():
        raise ValueError("Use 1 for deposits, 0 for sampled background, and blank, -1 or 2 for unlabeled nodes.")
    nodes["label"] = labels.astype(int)
    if nodes.loc[nodes.label >= 0, "group"].isna().any():
        raise ValueError("Each labeled node needs a spatial group.")
    for col in selected:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float).replace([np.inf, -np.inf, -9999], np.nan)
        if df[col].isna().all():
            raise ValueError(f"Column {col!r} contains no usable values.")
    return df, nodes, cfg
