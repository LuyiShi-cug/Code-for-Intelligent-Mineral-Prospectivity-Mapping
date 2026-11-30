"""Run graph construction, model training, validation, interpretation and mapping on a new grid."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from build_graphs import build_feature_matrix, build_graphs, graph_tensors
from explain import explain
from settings import ABLATIONS, MODELS, SEED, VIEWS, read_nodes, reset_seed, training_settings
from train_models import build_model, fit_encoder, fit_forest, fit_head, supervised_from_scratch
from validation import evaluate, lodo, paired_stats, protocols


def run(args):
    reset_seed()
    if min(args.pretrain_epochs, args.head_epochs, args.proxy_epochs, args.threads) < 1:
        raise ValueError("Epoch counts and CPU threads must be positive.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    raw, nodes, cfg = read_nodes(args.nodes, args.config)
    splits = protocols(nodes, cfg["holdout"])
    step = float(cfg.get("grid_step", 1000)); radius = float(cfg.get("neighbor_distance", 1.5*step))
    edges = build_graphs(nodes, raw, cfg["geochemistry"], step, radius)
    out = args.output.resolve(); source = Path(__file__).resolve().parent
    if out == source or source in out.parents:
        raise ValueError("Choose a new output directory outside the source folder.")
    out.mkdir(parents=True, exist_ok=False)
    graphs, fits = out / "graphs", out / "fits"
    graphs.mkdir(); fits.mkdir()
    for v, edge in edges.items():
        edge.to_csv(graphs / (v + ".csv"), index=False)
    if "proxy_training" in cfg:
        from train_proxies import fit_proxies
        proxy_dir = out / "proxies"; proxy_dir.mkdir()
        proxies = fit_proxies(raw, cfg, edges, device, proxy_dir, args.proxy_epochs, args.proxy_diagnostics)
    else:
        if args.proxy_diagnostics:
            raise ValueError("Proxy diagnostics require proxy_training in the schema.")
        proxies = {v: raw[cfg["proxy_columns"][v]].to_numpy() for v in VIEWS[:2]}
    features = raw[cfg["geochemistry"]].copy()
    features.columns = [f"clr_{i}" for i in range(features.shape[1])]
    for v in VIEWS[:2]:
        features[v] = proxies[v]
    x_np = build_feature_matrix(features, list(features))[0]
    x = torch.tensor(x_np, device=device)
    labels = nodes.label.to_numpy()
    data = nodes[["node_id", "x", "y", "label"]].copy()
    for v in VIEWS[:2]:
        data[f"proxy_{v}"] = proxies[v]
    dep = edges["deposition"]
    ends = dep[["source", "target"]].to_numpy(dtype=int).T.ravel()
    count = np.bincount(ends, minlength=len(nodes))
    data["mean_deposition_weight"] = np.divide(np.bincount(ends, weights=np.tile(dep.weight, 2), minlength=len(nodes)),
                                              count, out=np.full(len(nodes), np.nan), where=count > 0)
    for protocol, (train, test) in splits.items():
        tags = np.full(len(nodes), "unlabeled", dtype=object); tags[train] = "train"; tags[test] = "test"
        data[f"split_{protocol}"] = tags
    train_args = training_settings(args.pretrain_epochs, args.head_epochs)
    results, folds, counts = [], [], []
    for name in (*MODELS, *ABLATIONS):
        print(f"Training: {name}", flush=True)
        if name == "random_forest":
            def fit(idx):
                return fit_forest(x_np, labels, idx)
        else:
            adjs, pairs = graph_tensors(edges, len(x), device, name)
            model = build_model(name, x.shape[1], device)
            if name == "no_pretraining":
                def fit(idx):
                    reset_seed()
                    return supervised_from_scratch(model, x, adjs, labels, idx, train_args)
            else:
                z = fit_encoder(name, model, x, adjs, pairs, train_args, fits)
                def fit(idx):
                    return fit_head(z, labels, idx, train_args)
        for protocol, (train, test) in splits.items():
            if name in ABLATIONS and protocol != "random":
                continue
            head, prob = fit(train)
            results.append(dict(model=name, protocol=protocol, **evaluate(prob, labels, train, test)))
            if name in ABLATIONS:
                torch.save(head.state_dict(), fits / f"{name}_{protocol}_head.pt")
                if name == "no_pretraining":
                    torch.save(model.state_dict(), fits / f"{name}_encoder.pt")
            if name in MODELS:
                data[f"prob_{name}_{protocol}"] = prob
                if name == "random_forest":
                    joblib.dump(head, fits / f"{name}_{protocol}.joblib")
                else:
                    torch.save(head.state_dict(), fits / f"{name}_{protocol}_head.pt")
                    if protocol == "random":
                        counts.append(dict(model=name, pretraining_parameters=sum(p.numel() for p in model.parameters()),
                                           classifier_parameters=sum(p.numel() for p in head.parameters())))
                if name == "full" and protocol == "random":
                    explain(model, head, x, adjs, nodes, prob, out)
        if name in MODELS:
            table = lodo(nodes, lambda idx: fit(idx)[1]); table["model"] = name; folds.append(table)
    all_folds = pd.concat(folds, ignore_index=True)
    all_folds.to_csv(out / "lodo_folds.csv", index=False)
    all_folds.groupby("model").rank_score.mean().rename("lodo_ranking_auc").to_csv(out / "lodo_summary.csv")
    paired_stats(all_folds).to_csv(out / "paired_comparisons.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "parameters.csv", index=False)
    pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)
    data.to_csv(out / "node_predictions.csv", index=False)
    (out / "settings.json").write_text(json.dumps(dict(seed=SEED, grid_step=step, neighbor_distance=radius,
        training=vars(train_args), proxy_epochs=args.proxy_epochs, device=str(device)), indent=2), encoding="utf-8")
    from visualize import plot_results
    plot_results(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("nodes", "config", "output"):
        cli.add_argument("--"+arg, type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--pretrain-epochs", type=int, default=80)
    cli.add_argument("--head-epochs", type=int, default=300)
    cli.add_argument("--proxy-epochs", type=int, default=300)
    cli.add_argument("--proxy-diagnostics", action="store_true")
    run(cli.parse_args())


if __name__ == "__main__":
    main()
