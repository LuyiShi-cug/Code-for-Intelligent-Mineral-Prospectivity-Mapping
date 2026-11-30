"""Measure how replacing each branch by its regional mean changes predicted probabilities."""

from typing import Dict

import numpy as np
import pandas as pd
import torch

from settings import VIEWS


def predict_with_view_occlusion(
    model: torch.nn.Module,
    clf: torch.nn.Module,
    x: torch.Tensor,
    adjs: Dict[str, torch.Tensor],
    view_name: str,
    mode: str,
) -> np.ndarray:
    with torch.no_grad():
        h_source = model.source_encoder(x, adjs["source"])
        h_transport = model.transport_encoder(x, adjs["transport"])
        h_deposition = model.deposition_encoder(x, adjs["deposition"])
        views = {
            "source": h_source,
            "transport": h_transport,
            "deposition": h_deposition,
        }
        if mode == "zero":
            views[view_name] = torch.zeros_like(views[view_name])
        else:
            mean_view = views[view_name].mean(dim=0, keepdim=True)
            views[view_name] = mean_view.expand_as(views[view_name])
        view_stack = torch.stack([views["source"], views["transport"], views["deposition"]], dim=1)
        fused, _ = model.view_attention(view_stack)
        z = model.transformer(fused)
        prob = torch.sigmoid(clf(z)).detach().cpu().numpy()
    return prob


def explain(model, head, x, adjs, nodes, prob, output):
    from validation import percentile
    model.eval(); head.eval()
    data = pd.DataFrame({"node_id": nodes.node_id, "full_probability": prob})
    with torch.no_grad():
        attention = model.encode(x, adjs)[2].cpu().numpy()
    regions = [("all", "all", np.ones(len(nodes), bool)), ("deposit", "all", nodes.label.to_numpy() == 1),
               ("top_decile", "all", percentile(prob) >= 0.9)]
    for kind in ("unit", "fault"):
        from build_graphs import normalize_empty_series
        values = normalize_empty_series(nodes[kind])
        for key, indices in values.dropna().groupby(values.dropna()).groups.items():
            regions.append((kind, key, np.asarray(indices)))
    summaries = []
    for j, v in enumerate(VIEWS):
        other = predict_with_view_occlusion(model, head, x, adjs, v, "mean")
        delta = prob - other
        data[f"attention_{v}"] = attention[:, j]
        data[f"masked_{v}"] = other
        data[f"delta_{v}"] = delta
        for kind, key, sel in regions:
            d = delta[sel]
            if len(d):
                summaries.append(dict(branch=v, subset=kind, value=key, n=len(d), mean_delta=d.mean(),
                                      mean_absolute_delta=np.abs(d).mean(), positive_fraction=(d > 0).mean(),
                                      mean_attention=attention[sel, j].mean()))
    data.to_csv(output / "interpretation.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "masking_summary.csv", index=False)
