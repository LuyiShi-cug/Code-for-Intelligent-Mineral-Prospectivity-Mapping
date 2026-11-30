"""Pretrain graph encoders and fit the prediction heads and component ablations."""

import argparse
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import RandomForestClassifier

from settings import SEED, VIEWS, reset_seed
from model import (LinearBranch, MeanAttention, MLPClassifier, MultiSubgraphSSLTransformer, SingleSpatialModel)


def mask_features(x: torch.Tensor, mask_rate: float) -> Tuple[torch.Tensor, torch.Tensor]:
    mask = torch.rand_like(x) < mask_rate
    x_masked = x.clone()
    x_masked[mask] = 0.0
    return x_masked, mask


def edge_contrastive_loss(
    h: torch.Tensor,
    edge_pairs: torch.Tensor,
    n_nodes: int,
    sample_size: int,
    temperature: float,
) -> torch.Tensor:
    if edge_pairs.numel() == 0:
        return h.new_tensor(0.0)
    n_edges = edge_pairs.shape[1]
    m = min(sample_size, n_edges)
    idx = torch.randint(0, n_edges, (m,), device=h.device)
    pos = edge_pairs[:, idx]

    neg_src = torch.randint(0, n_nodes, (m,), device=h.device)
    neg_dst = torch.randint(0, n_nodes, (m,), device=h.device)
    same = neg_src == neg_dst
    if same.any():
        neg_dst[same] = (neg_dst[same] + 1) % n_nodes

    h_norm = F.normalize(h, dim=1)
    pos_logits = torch.sum(h_norm[pos[0]] * h_norm[pos[1]], dim=1) / temperature
    neg_logits = torch.sum(h_norm[neg_src] * h_norm[neg_dst], dim=1) / temperature
    logits = torch.cat([pos_logits, neg_logits], dim=0)
    labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
    return F.binary_cross_entropy_with_logits(logits, labels)


def pretrain_model(
    model: MultiSubgraphSSLTransformer,
    x: torch.Tensor,
    adjs: Dict[str, torch.Tensor],
    edge_index: Dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> pd.DataFrame:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_pretrain, weight_decay=args.weight_decay)
    rows = []
    n_nodes = x.shape[0]
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train()
        x_masked, mask = mask_features(x, args.mask_rate)
        optimizer.zero_grad(set_to_none=True)
        recon, _, views, _ = model(x_masked, adjs)
        if mask.any():
            recon_loss = F.mse_loss(recon[mask], x[mask])
        else:
            recon_loss = F.mse_loss(recon, x)
        contrast_losses = []
        for graph_name in ["source", "transport", "deposition"]:
            contrast_losses.append(
                edge_contrastive_loss(
                    views[graph_name],
                    edge_index[graph_name],
                    n_nodes=n_nodes,
                    sample_size=args.contrast_edges_per_graph,
                    temperature=args.temperature,
                )
            )
        contrast_loss = torch.stack(contrast_losses).mean()
        total_loss = recon_loss + args.lambda_contrast * contrast_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        row = {
            "epoch": epoch,
            "pretrain_total_loss": float(total_loss.detach().cpu()),
            "reconstruction_loss": float(recon_loss.detach().cpu()),
            "contrast_loss": float(contrast_loss.detach().cpu()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def compute_embeddings(
    model: MultiSubgraphSSLTransformer, x: torch.Tensor, adjs: Dict[str, torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        recon, z, _, attn = model(x, adjs)
    return z.detach(), attn.detach(), recon.detach()


def contrastive_loss(h: torch.Tensor, edge_index: torch.Tensor, n_nodes: int, sample_size: int = 12000) -> torch.Tensor:
    if edge_index.numel() == 0:
        return h.new_tensor(0.0)
    m = min(sample_size, edge_index.shape[1])
    idx = torch.randint(0, edge_index.shape[1], (m,), device=h.device)
    pos = edge_index[:, idx]
    neg_src = torch.randint(0, n_nodes, (m,), device=h.device)
    neg_dst = torch.randint(0, n_nodes, (m,), device=h.device)
    same = neg_src == neg_dst
    if same.any():
        neg_dst[same] = (neg_dst[same] + 1) % n_nodes
    hn = F.normalize(h, dim=1)
    pos_logits = torch.sum(hn[pos[0]] * hn[pos[1]], dim=1) / 0.2
    neg_logits = torch.sum(hn[neg_src] * hn[neg_dst], dim=1) / 0.2
    logits = torch.cat([pos_logits, neg_logits])
    labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)])
    return F.binary_cross_entropy_with_logits(logits, labels)


def pretrain_single(model, x, adj, edge_index, epochs: int):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        x_masked, mask = mask_features(x, 0.30)
        optimizer.zero_grad(set_to_none=True)
        recon, _, h = model(x_masked, adj)
        rec = F.mse_loss(recon[mask], x[mask]) if mask.any() else F.mse_loss(recon, x)
        con = contrastive_loss(h, edge_index, x.shape[0])
        loss = rec + 0.10 * con
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss.detach()), "reconstruction": float(rec.detach()), "contrast": float(con.detach())})
    return history


def contrastive(h, edge_index, n_nodes, sample_size=12000, temperature=0.2):
    return edge_contrastive_loss(h, edge_index, n_nodes, sample_size, temperature)


def pretrain_no_reconstruction(model, x, adjs, edge_index, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_pretrain, weight_decay=args.weight_decay)
    rows = []
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train()
        masked, _ = mask_features(x, args.mask_rate)
        opt.zero_grad(set_to_none=True)
        # Keep the full forward pass and its dropout draws; only the objective changes.
        _, _, views, _ = model(masked, adjs)
        branch_losses = [
            contrastive(views[v], edge_index[v], x.shape[0],
                        sample_size=args.contrast_edges_per_graph, temperature=args.temperature)
            for v in VIEWS
        ]
        branch_loss = torch.stack(branch_losses).mean()
        loss = args.lambda_contrast * branch_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        rows.append({"epoch": epoch, "contrastive_loss": float(branch_loss.detach()),
                     "pretrain_total_loss": float(loss.detach())})
    return pd.DataFrame(rows)


def supervised_from_scratch(model, x, adjs, labels, train_idx, args):
    clf = MLPClassifier(64, 32, 0.2).to(x.device)
    model.train()
    clf.train()
    params = list(model.parameters()) + list(clf.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr_finetune, weight_decay=args.weight_decay)
    y = torch.tensor(labels.astype(np.float32), device=x.device)
    train_tensor = torch.tensor(train_idx, dtype=torch.long, device=x.device)
    for epoch in range(1, args.finetune_epochs + 1):
        model.train(); clf.train(); opt.zero_grad(set_to_none=True)
        z, _, _ = model.encode(x, adjs)
        logits = clf(z[train_tensor])
        loss = F.binary_cross_entropy_with_logits(logits, y[train_tensor])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
    model.eval(); clf.eval()
    with torch.no_grad():
        z, _, _ = model.encode(x, adjs)
        prob = torch.sigmoid(clf(z)).detach().cpu().numpy()
    return clf, prob


def build_model(name, n_features, device):
    reset_seed()
    if name == "unified":
        return SingleSpatialModel(n_features, 64, 64).to(device)
    model = MultiSubgraphSSLTransformer(n_features, 64, 2, 1, 4, "global_token", 64, 0.2)
    if name == "no_transformer":
        model.transformer = nn.Identity()
    elif name == "no_attention":
        model.view_attention = MeanAttention()
    elif name == "linear_encoder":
        for v in VIEWS:
            setattr(model, v + "_encoder", LinearBranch(n_features))
    return model.to(device)


def fit_encoder(name, model, x, adjs, indices, args, output):
    if name == "unified":
        history = pretrain_single(model, x, adjs["spatial"], indices["spatial"], args.pretrain_epochs)
        model.eval()
        with torch.no_grad():
            z = model.encode(x, adjs["spatial"])[0].detach()
    else:
        train_fn = pretrain_no_reconstruction if name == "no_reconstruction" else pretrain_model
        history = train_fn(model, x, adjs, indices, args)
        z, _, _ = compute_embeddings(model, x, adjs)
    pd.DataFrame(history).to_csv(output / f"{name}_pretraining.csv", index=False)
    torch.save(model.state_dict(), output / f"{name}_encoder.pt")
    return z


def fit_head(z, labels, train, args):
    reset_seed()
    head = MLPClassifier(z.shape[1], args.mlp_hidden_dim, args.dropout).to(z.device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr_finetune, weight_decay=args.weight_decay)
    idx = torch.as_tensor(train, device=z.device)
    y = torch.as_tensor(labels[train], dtype=torch.float32, device=z.device)
    train_z = z[idx].detach()
    for _ in range(args.finetune_epochs):
        head.train()
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(train_z), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()
    head.eval()
    with torch.no_grad():
        prob = torch.sigmoid(head(z)).cpu().numpy()
    return head, prob


def fit_forest(x, labels, train):
    model = RandomForestClassifier(n_estimators=500, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=4)
    model.fit(x[train], labels[train])
    return model, model.predict_proba(x)[:, list(model.classes_).index(1)]
