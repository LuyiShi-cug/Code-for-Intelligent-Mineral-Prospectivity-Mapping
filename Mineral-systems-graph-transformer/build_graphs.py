"""Build the spatial, source, transport and deposition graphs from prepared node attributes."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from settings import SEED, VIEWS


def normalize_empty_series(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip()
    return normalized.mask(
        normalized.isna()
        | (normalized == "")
        | (normalized.str.lower() == "nan")
        | (normalized.str.lower() == "none")
        | normalized.str.fullmatch(r"0(?:\.0+)?").fillna(False)
    )


def zscore_matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    x = df[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    med = np.nanmedian(x, axis=0)
    inds = np.where(np.isnan(x))
    if inds[0].size:
        x[inds] = np.take(med, inds[1])

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0.0] = 1.0
    return (x - mean) / std


def build_neighbor_pairs(
    df: pd.DataFrame,
    neighbor_distance: float,
    grid_step: float,
) -> list[tuple[int, int, float]]:
    coord_to_index: dict[tuple[int, int], int] = {}

    for idx, row in df[["x", "y"]].iterrows():
        x_key = int(round(float(row["x"]) / grid_step))
        y_key = int(round(float(row["y"]) / grid_step))
        key = (x_key, y_key)

        if key in coord_to_index:
            raise ValueError('Invalid input.')

        coord_to_index[key] = int(idx)

    max_offset = int(np.ceil(neighbor_distance / grid_step))
    offsets: list[tuple[int, int]] = []

    for dx in range(-max_offset, max_offset + 1):
        for dy in range(-max_offset, max_offset + 1):
            if dx == 0 and dy == 0:
                continue

            dist = float(np.hypot(dx * grid_step, dy * grid_step))
            if dist <= neighbor_distance + 1e-9:
                offsets.append((dx, dy))

    pairs: list[tuple[int, int, float]] = []

    for (x_key, y_key), source in coord_to_index.items():
        for dx, dy in offsets:
            target = coord_to_index.get((x_key + dx, y_key + dy))
            if target is None:
                continue

            distance = float(np.hypot(dx * grid_step, dy * grid_step))
            pairs.append((source, target, distance))

    return pairs


def build_geochem_edges(
    df: pd.DataFrame,
    pairs: list[tuple[int, int, float]],
    z: np.ndarray,
) -> pd.DataFrame:
    norms = np.linalg.norm(z, axis=1)
    norms[norms == 0.0] = 1.0

    records = []
    node_ids = df["node_id"].to_numpy()

    for source, target, distance in pairs:
        cosine = float(np.dot(z[source], z[target]) / (norms[source] * norms[target]))

        if cosine <= 0.0:
            continue

        records.append(
            {
                "source": source,
                "target": target,
                "source_node_id": node_ids[source],
                "target_node_id": node_ids[target],
                "distance": distance,
                "cosine_similarity": cosine,
                "weight": cosine,
            }
        )

    return pd.DataFrame.from_records(records)


def build_litho_edges(
    df: pd.DataFrame,
    pairs: list[tuple[int, int, float]],
    litho: pd.Series,
) -> pd.DataFrame:
    records = []
    node_ids = df["node_id"].to_numpy()
    litho_values = litho.to_numpy()

    for source, target, distance in pairs:
        source_unit = litho_values[source]
        target_unit = litho_values[target]

        if pd.isna(source_unit) or pd.isna(target_unit):
            continue

        if source_unit != target_unit:
            continue

        records.append(
            {
                "source": source,
                "target": target,
                "source_node_id": node_ids[source],
                "target_node_id": node_ids[target],
                "distance": distance,
                "unit": str(source_unit),
                "weight": 1.0,
            }
        )

    return pd.DataFrame.from_records(records)


def build_fault_edges(
    df: pd.DataFrame,
    pairs: list[tuple[int, int, float]],
    fault: pd.Series,
) -> pd.DataFrame:
    records = []
    node_ids = df["node_id"].to_numpy()
    fault_values = fault.to_numpy()

    for source, target, distance in pairs:
        source_fault = fault_values[source]
        target_fault = fault_values[target]

        if pd.isna(source_fault) or pd.isna(target_fault):
            continue

        if source_fault != target_fault:
            continue

        records.append(
            {
                "source": source,
                "target": target,
                "source_node_id": node_ids[source],
                "target_node_id": node_ids[target],
                "distance": distance,
                "fault": str(source_fault),
                "weight": 1.0,
            }
        )

    return pd.DataFrame.from_records(records)


def make_normalized_adjacency(
    src: np.ndarray, dst: np.ndarray, weight: np.ndarray, n_nodes: int, device: torch.device
) -> torch.Tensor:
    row = np.concatenate([src, dst, np.arange(n_nodes, dtype=np.int64)])
    col = np.concatenate([dst, src, np.arange(n_nodes, dtype=np.int64)])
    val = np.concatenate([weight, weight, np.ones(n_nodes, dtype=np.float32)])

    indices = torch.tensor(np.vstack([row, col]), dtype=torch.long, device=device)
    values = torch.tensor(val, dtype=torch.float32, device=device)
    adj = torch.sparse_coo_tensor(indices, values, (n_nodes, n_nodes), device=device).coalesce()

    idx = adj.indices()
    vals = adj.values()
    deg = torch.sparse.sum(adj, dim=1).to_dense().clamp_min(1e-12)
    norm_vals = vals * torch.rsqrt(deg[idx[0]]) * torch.rsqrt(deg[idx[1]])
    return torch.sparse_coo_tensor(idx, norm_vals, (n_nodes, n_nodes), device=device).coalesce()


def build_feature_matrix(
    df: pd.DataFrame, feature_cols: List[str]
) -> Tuple[np.ndarray, pd.Series, pd.Series, Dict[str, float]]:
    x_df = df[feature_cols].copy()
    for col in feature_cols:
        x_df[col] = pd.to_numeric(x_df[col], errors="coerce")
    x_df = x_df.replace([-9999, -9999.0, np.inf, -np.inf], np.nan)
    medians = x_df.median(numeric_only=True)
    x_df = x_df.fillna(medians).fillna(0.0)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_df.values.astype(np.float32)).astype(np.float32)
    missing_rate = df[feature_cols].replace([-9999, -9999.0], np.nan).isna().mean().to_dict()
    return x_scaled, medians, pd.Series(scaler.mean_, index=feature_cols), missing_rate


def build_graphs(nodes, clr, names, step, radius):
    if not (np.isfinite(step) and np.isfinite(radius) and step > 0 and radius >= step):
        raise ValueError("Use a positive grid step and a neighborhood radius of at least one step.")
    frame = nodes.copy()
    xy = frame[["x", "y"]].to_numpy()
    lattice = (xy - xy.min(axis=0)) / step
    if not np.allclose(lattice, np.rint(lattice), atol=1e-5, rtol=0):
        raise ValueError("Coordinates must be centers of a regular square grid.")
    frame[["x", "y"]] = np.rint(lattice) * step
    pairs = build_neighbor_pairs(frame, radius, step)
    if not pairs:
        raise ValueError("No spatial edges found with the given grid step and radius.")
    spatial = pd.DataFrame([(i, j, 1.0) for i, j, _ in pairs if i < j], columns=["source", "target", "weight"])
    spatial = spatial.sort_values(["source", "target"]).reset_index(drop=True)
    geo = (build_litho_edges(frame, pairs, normalize_empty_series(frame.unit)),
           build_fault_edges(frame, pairs, normalize_empty_series(frame.fault)),
           build_geochem_edges(frame, pairs, zscore_matrix(clr, names)))
    edges = {"spatial": spatial}
    pairs_by_row = []
    neighbors = {}
    for i, j, _ in pairs:
        dx, dy = np.rint(lattice[j] - lattice[i]).astype(int)
        if dx > 0 or (dx == 0 and dy > 0):
            neighbors.setdefault(i, []).append(((int(dx), int(dy)), j))
    priority = {(1, 0): 0, (0, 1): 1, (1, 1): 2, (1, -1): 3}
    for i, local in sorted(neighbors.items()):
        for _, j in sorted(local, key=lambda item: (priority.get(item[0], 4), item[0])):
            pairs_by_row.append((i, j, 1.0))
    edges["unified"] = pd.DataFrame(pairs_by_row, columns=spatial.columns)
    for name, table in zip(VIEWS, geo):
        table = table.reindex(columns=spatial.columns)
        edges[name] = table.loc[table.source < table.target].sort_values(["source", "target"]).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    for name in VIEWS:
        edges["random_" + name] = spatial.loc[rng.random(len(spatial)) < 0.5].reset_index(drop=True)
    return edges


def graph_tensors(edges, n, device, name):
    mapping = ({"spatial": "unified"} if name == "unified" else
               {v: ("random_" + v if name == "random_edges" else v) for v in VIEWS})
    adjs, indices = {}, {}
    for key, table_name in mapping.items():
        table = edges[table_name]
        src, dst = table[["source", "target"]].to_numpy(dtype=np.int64).T
        adjs[key] = make_normalized_adjacency(src, dst, table.weight.to_numpy(np.float32), n, device)
        indices[key] = torch.tensor(np.stack([src, dst]), dtype=torch.long, device=device)
    return adjs, indices
