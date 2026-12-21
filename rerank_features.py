"""Create Top-20 features from models trained exclusively on the support partition."""


import numpy as np
import torch
from torch.nn import functional as F

from .dataset import Fold, ROOT
from .model import SetGraph, build_features
from .train import (
    SEEDS,
    GRAPH_RATIO,
    edge_model,
    train_edges,
    train_graph,
    train_models,
    episodes,
    resource_hashes,
)

K = 20
BASE_MODEL = ROOT / "result/deep_herb_full_2026/model.pt"


def group_folds(data, train, seed=747, folds=5):
    """All occurrences of a herb set go to the same held-out partition."""
    keys = [tuple(sorted(data.labels[u])) for u in train]
    unique = sorted(set(keys))
    assignment = dict(zip(unique, np.random.default_rng(seed).permutation(len(unique)) % folds))
    ids = np.array([assignment[key] for key in keys])
    users = np.array(train)
    for i in range(folds):
        yield users[ids != i].tolist(), users[ids == i].tolist()


def fit_member(fold, inputs, i):
    # Rotate single members for OOF training. Final inference uses the full ensemble.
    seed = SEEDS[i % len(SEEDS)]
    torch.manual_seed(seed)
    graph = train_graph(fold, SetGraph(fold).to(fold.data.device))
    examples = episodes(fold.data, fold.train, 2026 + i)
    torch.manual_seed(seed)
    edge = train_edges(edge_model(inputs), examples)
    return {"graph": graph, "edge": edge, "graph_ratio": GRAPH_RATIO}


@torch.no_grad()
def branch_scores(fold, inputs, states):
    graph = SetGraph(fold).to(fold.data.device).eval()
    edge = edge_model(inputs).eval()
    ids = inputs[4]
    batches = torch.arange(len(ids), device=ids.device).split(96)
    g = []
    e = []
    for state in states["graph"]:
        graph.load_state_dict(state)
        g.append(graph(fold.xq).gather(1, ids))
    for state in states["edge"]:
        edge.load_state_dict(state)
        e.append(torch.cat([edge(inputs, batch) for batch in batches]))
    graph_raw, edge_raw = torch.stack(g), torch.stack(e)
    # Match stage one's accumulation order to keep its Top-5 exactly reproducible.
    graph_score = F.logsigmoid(sum(g) / len(g))
    edge_score = sum(e) / len(e)
    ratio = states["graph_ratio"]
    base = (1 - ratio) * edge_score + ratio * graph_score
    if not torch.isfinite(base).all():
        raise ValueError("Non-finite first-stage logits")
    # Stable tie resolution by herb ID.
    by_id = ids.argsort(dim=1)
    rank = base.gather(1, by_id).argsort(dim=1, descending=True, stable=True)
    top = by_id.gather(1, rank[:, :K])
    g_std = F.logsigmoid(graph_raw).std(0)
    e_std = edge_raw.log_softmax(-1).std(0)
    return top, [a.gather(1, top) for a in (base, graph_score, edge_score, g_std, e_std)]


@torch.no_grad()
def pack(fold, inputs, states):
    """One row per symptom set. No query label is used to construct features."""
    top, (base, graph, edge, g_std, e_std) = branch_scores(fold, inputs, states)
    ids = inputs[4].gather(1, top)
    context = inputs[1].gather(1, top[..., None].expand(-1, -1, inputs[1].size(-1)))
    q = fold.xq
    size = q.sum(1, keepdim=True)
    mean_edges = (q @ inputs[0].flatten(1) / size).view(len(q), -1, inputs[0].size(-1))
    mean_edges = mean_edges.gather(1, ids[..., None].expand(-1, -1, mean_edges.size(-1)))

    # Within the Top-20, how often does a herb co-occur with other candidates?
    pair = fold.h_graph[ids[:, :, None], ids[:, None, :]]
    denom = fold.h_graph.sum(1)[ids].clamp_min(0.001)
    pair_norm = pair / denom.unsqueeze(-1)
    prob = base.softmax(1)
    agreement = (pair_norm @ prob.unsqueeze(2)).squeeze(2)
    # Counts across independent herb sets distinguish many prescriptions from copies.
    distinct = {}
    for user in fold.train:
        key = (fold.data.row[user], tuple(sorted(fold.data.labels[user])))
        distinct[key] = distinct.get(key, 0) + 1
    unique = torch.zeros(len(fold.data.keys), len(fold.data.herbs))
    unique_count = torch.zeros(len(fold.data.keys), 1)
    for row, recipe in distinct:
        unique[row, list(recipe)] += 1
        unique_count[row] += 1
    unique = unique.to(ids.device)[fold.q].gather(1, ids)
    unique_count = unique_count.to(ids.device)[fold.q]
    norm_g = graph - graph.mean(1, keepdim=True)
    norm_e = edge - edge.mean(1, keepdim=True)
    values = [
        base - base[:, 4:5],
        norm_g,
        norm_e,
        norm_g - norm_e,
        graph,
        g_std,
        e_std,
        torch.log1p(100 * agreement),
        torch.log1p(10 * pair_norm.sum(-1)),
        torch.log1p(10 * pair_norm[:, :, :5].sum(-1)),
        unique.log1p(),
        unique_count.expand_as(unique).log1p(),
    ]
    x = torch.cat([torch.stack(values, dim=-1), context, mean_edges], dim=-1)
    return {
        "x": x,
        "ids": ids,
        "base": base,
        "pair": torch.log1p(100 * pair),
        "inverse": fold.inverse,
        "users": torch.tensor(fold.query, device=ids.device),
    }


def oof_data(data, train, seed=747):
    parts = []
    for i, (fit, held) in enumerate(group_folds(data, train, seed)):
        print(f"  OOF {i + 1}/5: support={len(fit)}, held={len(held)}", flush=True)
        fold = Fold(data, fit, held, supervision=True)
        inputs = build_features(fold, max_items=128)
        states = fit_member(fold, inputs, i)
        part = pack(fold, inputs, states)
        target = fold.truth.new_zeros((len(fold.q), len(data.herbs)))
        target.index_add_(0, fold.inverse, fold.truth)
        part["target"] = target.gather(1, part["ids"])
        part["count"] = torch.bincount(fold.inverse, minlength=len(fold.q)).float()
        parts.append(part)
    users = torch.cat([p["users"] for p in parts]).tolist()
    if sorted(users) != sorted(train):
        raise RuntimeError("OOF coverage error")
    return {
        k: torch.cat([p[k] for p in parts]) for k in ("x", "base", "ids", "pair", "target", "count")
    }


def candidate_data(data, train, query, full):
    fold = Fold(data, train, query)
    inputs = build_features(fold, max_items=128)
    if full:
        states = torch.load(BASE_MODEL, map_location="cpu", weights_only=True)
        if states["train_ids"] != train or states["resources"] != resource_hashes():
            raise ValueError("First-stage checkpoint does not match this dataset")
    else:
        states = train_models(fold, inputs)
    return pack(fold, inputs, states)
