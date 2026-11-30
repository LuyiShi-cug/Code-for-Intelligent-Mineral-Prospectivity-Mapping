"""Draw English prospectivity maps and validation figures from the saved experiment outputs."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve

from settings import ABLATIONS, MODELS, VIEWS
from validation import percentile, success_curve

TITLES = ("Multi-subgraph model", "Unified spatial graph", "Random three-branch graph", "Random forest")
COLORS = ("#0877b2", "#e27c18", "#168940", "#9154a1")
ZONES = ("#eceeec", "#b6d4c1", "#edc57a", "#aa4634")
PROTOCOLS = {"random": "Stratified random split", "spatial": "Spatial holdout"}


def plot_results(out):
    out = Path(out)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "pdf.fonttype": 42})
    d = pd.read_csv(out / "node_predictions.csv", dtype={"node_id": str}, keep_default_na=False, na_values=[""])
    interp = pd.read_csv(out / "interpretation.csv", dtype={"node_id": str}, keep_default_na=False, na_values=[""])
    interp = interp.set_index("node_id").loc[d.node_id].reset_index()
    fold = pd.read_csv(out / "lodo_folds.csv")
    figdir = out / "figures"; figdir.mkdir(exist_ok=True)
    step = json.loads((out / "settings.json").read_text())["grid_step"] / 1000
    xy = d[["x", "y"]].to_numpy()/1000; xy -= xy.min(0)
    ij = np.rint(xy / step).astype(int); nx, ny = ij.max(0) + 1
    bounds = (-0.5*step, (nx-0.5)*step, -0.5*step, (ny-0.5)*step)
    def tile(ax, v, cmap, norm=None):
        if int(nx)*int(ny) <= 4000000:
            field = np.full((ny, nx), np.nan); field[ij[:, 1], ij[:, 0]] = v
            im = ax.imshow(field, origin="lower", extent=bounds, interpolation="nearest", cmap=cmap, norm=norm)
        else:
            im = ax.scatter(*xy.T, c=v, s=5, marker="s", linewidths=0, cmap=cmap, norm=norm, rasterized=True)
        ax.set(xlabel="Relative easting (km)", ylabel="Relative northing (km)", aspect="equal")
        return im
    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(figdir / f"{name}.{ext}", dpi=250, bbox_inches="tight")
        plt.close(fig)
    def mark(ax, sel, symbol, color, label=None):
        ax.scatter(*xy[sel].T, marker=symbol, s=45, facecolor=color, edgecolor="#232e38", lw=0.7, label=label)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, (p, title) in zip(axes, PROTOCOLS.items()):
        tile(ax, np.zeros(len(d)), ListedColormap(["#e8edeb"]))
        for tag, color in (("train", "white"), ("test", "#eb8d42")):
            for y, sym, name in ((0, "o", "background"), (1, "*", "deposit")):
                mark(ax, (d["split_"+p] == tag) & (d.label == y), sym, color, tag.title()+" "+name)
        ax.set_title(title); ax.legend(fontsize=7)
    save(fig, "labeled_splits")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, v, color in zip(axes, VIEWS, COLORS):
        tile(ax, np.zeros(len(d)), ListedColormap(["#e8edeb"]))
        es = pd.read_csv(out / "graphs" / (v+".csv"))[["source", "target"]].to_numpy(int)
        ax.add_collection(LineCollection(xy[es], colors=color, lw=.45, rasterized=True)); ax.set_title(v.title()+" edges")
    save(fig, "subgraphs")
    for p, title in PROTOCOLS.items():
        fig, axes = plt.subplots(2, 2, figsize=(9, 7))
        for ax, model, name in zip(axes.flat, MODELS, TITLES):
            zones = np.digitize(percentile(d[f"prob_{model}_{p}"]), [.50, .70, .90])
            tile(ax, zones, ListedColormap(ZONES), Normalize(0, 3)); ax.set_title(name)
            mark(ax, (d["split_"+p] == "test") & (d.label == 1), "*", "white")
        handles = [Patch(facecolor=c, label=s) for c, s in zip(ZONES, ("0-50", "50-70", "70-90", "90-100"))]
        handles.append(Line2D([], [], ls="", marker="*", color="black", mfc="white", label="Held-out deposit"))
        fig.suptitle(title); fig.legend(handles=handles, ncol=5, loc="lower center", title="Within-map percentile")
        fig.tight_layout(rect=(0,.08,1,.96)); save(fig, "prospectivity_"+p)
    limit = max(.01, np.ceil(100*np.quantile(np.abs(interp[["delta_"+v for v in VIEWS]].to_numpy()), .99))/100)
    for key, frame, cols, titles, cmap, norm, caption in (
        ("proxy", d, ["proxy_source", "proxy_transport", "mean_deposition_weight"], ("Source proxy", "Transport proxy", "Mean deposition edge weight"), "viridis", Normalize(0,1), "Proxy score / mean edge weight"),
        ("attention", interp, ["attention_"+v for v in VIEWS], VIEWS, "viridis", Normalize(0,1), "Attention weight"),
        ("masking", interp, ["delta_"+v for v in VIEWS], VIEWS, "RdBu_r", Normalize(-limit,limit), "Full minus masked probability")):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
        for ax, col, name in zip(axes, cols, titles):
            image = tile(ax, frame[col], cmap, norm); ax.set_title(name.capitalize())
        fig.colorbar(image, ax=list(axes), shrink=.65, label=caption); save(fig, key)
    for mode in ("success_rate", "test_roc"):
        fig, axes = plt.subplots(1, 2, figsize=(9,4), constrained_layout=True)
        for ax, (p, title) in zip(axes, PROTOCOLS.items()):
            for model, name, color in zip(MODELS, TITLES, COLORS):
                prob = d[f"prob_{model}_{p}"].to_numpy(); sel = d["split_"+p] == "test"
                if mode == "success_rate":
                    a,b = success_curve(prob, d.label.to_numpy()); labels = ("Study area fraction", "Fraction of known deposits captured")
                else:
                    a,b,_ = roc_curve(d.label[sel], prob[sel]); labels = ("False positive rate", "True positive rate")
                ax.plot(a,b,color=color,label=name)
            ax.plot([0,1],[0,1],"--",color="0.6"); ax.set(xlabel=labels[0], ylabel=labels[1], title=title); ax.legend(fontsize=7)
        save(fig,mode)
    fig, ax = plt.subplots(figsize=(6,4), constrained_layout=True)
    for model, name, color in zip(MODELS,TITLES,COLORS):
        vals, n = np.unique(fold.loc[fold.model == model, "area_fraction"], return_counts=True)
        ax.step(np.r_[0,vals,1], np.r_[0,np.cumsum(n)/n.sum(),1], where="post", color=color, label=name)
    ax.set(xlabel="Top-ranked area fraction in each fold", ylabel="Fraction of held-out deposits captured", title="Leave-one-deposit-out validation"); ax.legend(fontsize=8); save(fig,"lodo_prediction_rate")
    paired = pd.read_csv(out / "paired_comparisons.csv").set_index("comparator")
    scores = fold.pivot(index="fold",columns="model",values="rank_score")
    fig, ax = plt.subplots(figsize=(7,3.5), constrained_layout=True)
    for j, name in enumerate(MODELS[1:]):
        dif = scores.full - scores[name]; row = paired.loc[name]
        ax.scatter(dif, j+np.linspace(-.12,.12,len(dif)), s=15, color="0.6")
        ax.plot([row.ci_low,row.ci_high],[j+.22]*2,color=COLORS[0]); ax.plot(row.difference,j+.22,"D",color=COLORS[0])
    ax.axvline(0,ls="--",color="0.6"); ax.set_yticks(range(3),TITLES[1:]); ax.set_xlabel("Paired rank score difference (full minus comparator)"); save(fig,"lodo_paired")
    metrics = pd.read_csv(out / "metrics.csv"); sub = metrics[metrics.protocol == "random"].set_index("model").loc[["full", *ABLATIONS]]
    fig, ax = plt.subplots(figsize=(6,3.5),constrained_layout=True); ax.scatter(sub.heldout_positive_rank_score,range(len(sub)),color=COLORS[0]); ax.set_yticks(range(len(sub)),[v.replace("_"," ").capitalize() for v in sub.index]); ax.invert_yaxis(); ax.set_xlabel("Mean held-out deposit rank score"); save(fig,"ablation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    plot_results(parser.parse_args().output)
