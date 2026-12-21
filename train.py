"""从项目根目录执行 python -m experiments.deep_herb.train。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

from data import write_submission
from metrics import f1_at_5
from .dataset import Corpus, Fold, ROOT, HERE
from .model import EdgePool, SetGraph, build_features

# 固定训练预算，所有外层验证折使用相同的参数和检查点。
GRAPH_STEPS = (45, 65, 85, 105, 125)
EDGE_STEPS = (140, 180, 220, 260, 300, 350)
SEEDS = (42, 137, 831)
GRAPH_RATIO = 0.20


def episodes(data, train, seed):
    """按完整药材集合分五折，折外处方的标签只用于损失。"""
    recipes = [tuple(sorted(data.labels[u])) for u in train]
    distinct = sorted(set(recipes))
    rng = np.random.default_rng(seed)
    assignment = dict(zip(distinct, rng.permutation(len(distinct)) % 5))
    fold_ids = np.array([assignment[k] for k in recipes])
    users = np.array(train)
    examples = []
    for i in range(5):
        fit = users[fold_ids != i].tolist()
        held = users[fold_ids == i].tolist()
        fold = Fold(data, fit, held, supervision=True)
        examples.append(build_features(fold, max_items=64, train_query=True))
    return examples


def update(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def snapshot(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def train_graph(fold, model):
    """逐记录带权 BCE 按输入集合等价聚合，保留每张处方的分母。"""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.008, weight_decay=0.02, fused=fold.x.is_cuda
    )
    states = []
    for step in range(1, max(GRAPH_STEPS) + 1):
        logits = model(fold.x)
        loss = (F.softplus(logits) * fold.weight - logits * fold.gain).sum() / fold.weight.sum()
        update(model, optimizer, loss)
        if step in GRAPH_STEPS:
            states.append(snapshot(model))
    return states


def train_edges(model, examples):
    """对每组候选联合归一化，目标权重为折外真实处方的累计命中收益。"""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.006, weight_decay=0.01, fused=examples[0][0].is_cuda
    )
    states = []
    for step in range(1, max(EDGE_STEPS) + 1):
        ex = examples[(step - 1) % len(examples)]
        target = ex[-1]
        batch = torch.arange(len(target), device=target.device)
        logits = model(ex, batch)
        loss = -(target * logits.log_softmax(1)).sum() / target.sum().clamp_min(1e-8)
        update(model, optimizer, loss)
        if step in EDGE_STEPS:
            states.append(snapshot(model))
    return states


def edge_model(features):
    return EdgePool(features[0].size(-1), features[1].size(-1)).to(features[0].device)


def train_models(fold, features):
    graph_states, edge_states = [], []
    for i, seed in enumerate(SEEDS):
        print(f"训练成员 {i+1}/{len(SEEDS)}，初始化种子 {seed}", flush=True)
        torch.manual_seed(seed)
        graph = SetGraph(fold).to(fold.data.device)
        graph_states.extend(train_graph(fold, graph))
        inner = episodes(fold.data, fold.train, 2026 + i)
        torch.manual_seed(seed)
        edge_states.extend(train_edges(edge_model(features), inner))
        del inner
    return {"graph": graph_states, "edge": edge_states, "graph_ratio": GRAPH_RATIO}


@torch.no_grad()
def infer(fold, features, states):
    graph = SetGraph(fold).to(fold.data.device).eval()
    edge = edge_model(features).eval()
    graph_logits = torch.zeros(len(fold.q), len(fold.data.herbs), device=fold.data.device)
    for state in states["graph"]:
        graph.load_state_dict(state)
        graph_logits.add_(graph(fold.xq))
    graph_logits.div_(len(states["graph"]))
    candidates = features[4]
    batches = torch.arange(len(candidates), device=candidates.device).split(96)
    edge_logits = graph_logits.new_zeros(candidates.shape)
    for state in states["edge"]:
        edge.load_state_dict(state)
        edge_logits.add_(torch.cat([edge(features, batch) for batch in batches]))
    edge_logits.div_(len(states["edge"]))
    if not torch.isfinite(edge_logits).all() or not torch.isfinite(graph_logits).all():
        raise ValueError("预测出现 NaN/Inf")
    # 概率的对数与排序分数按固定权重相加。两者都只比较组内高低。
    ratio = states["graph_ratio"]
    scores = (1 - ratio) * edge_logits + ratio * F.logsigmoid(graph_logits.gather(1, candidates))

    def ranked(values):
        return values.argsort(dim=1, descending=True, stable=True)[:, :5][fold.inverse].tolist()

    def expand(values):
        return torch.full_like(graph_logits, -torch.inf).scatter_(1, candidates, values)

    return {
        "graph": ranked(graph_logits),
        "edge": ranked(expand(edge_logits)),
        "combined": ranked(expand(scores)),
    }


def evaluate(fold, results):
    data = fold.data
    seen = {data.row[u] for u in fold.train}
    ids = fold.query
    strata = {
        "all": ids,
        "seen": [u for u in ids if data.row[u] in seen],
        "unseen": [u for u in ids if data.row[u] not in seen],
        "single": [u for u in ids if len(data.keys[data.row[u]]) == 1],
        "multi": [u for u in ids if len(data.keys[data.row[u]]) > 1],
    }
    report = {}
    for label, users in strata.items():
        truth = {u: data.labels[u] for u in users}
        report[label] = {"records": len(users)}
        if users:
            for name, predictions in results.items():
                report[label][name] = f1_at_5({u: predictions[u] for u in users}, truth)
    return report


def resource_hashes():
    # 推理会用到原始训练图和词表特征，防止重载时混用不同数据版本。
    files = [
        ROOT / "data" / name
        for name in (
            "items.csv",
            "symptoms.csv",
            "user_features.csv",
            "train_interactions.csv",
            "test.csv",
        )
    ]
    files += [ROOT / "features" / name for name in ("symptom_bge.npz", "herb_bge.npz")]
    files += [HERE / "semantic" / name for name in ("forward.pt", "reverse.pt")]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run(data, mode, seed, out, checkpoint=None):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"结果目录已有内容，请另选 --output-dir：{out}")
    train, query = data.split(mode, seed)
    fold = Fold(data, train, query)
    features = build_features(fold, max_items=128)
    print(f"{mode} seed={seed} train={len(train)} query={len(query)}", flush=True)
    if checkpoint is None:
        states = train_models(fold, features)
        states.update(
            train_ids=train,
            herbs=data.herbs,
            symptoms=data.names,
            mode=mode,
            split_seed=seed,
            resources=resource_hashes(),
        )
    else:
        states = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            resource_hashes() != states["resources"]
            or train != states["train_ids"]
            or data.herbs != states["herbs"]
            or data.names != states["symptoms"]
        ):
            raise ValueError("模型与数据、特征或划分版本不一致")
    results = {k: dict(zip(query, p)) for k, p in infer(fold, features, states).items()}
    report = {
        "mode": mode,
        "seed": seed,
        "train_records": len(train),
        "query_records": len(query),
        "train_groups": len(fold.tr),
        "query_groups": len(fold.q),
        "graph_ratio": states["graph_ratio"],
    }
    if mode != "full":
        report["scores"] = evaluate(fold, results)
        print(report["scores"]["all"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    if mode == "full" and checkpoint is None:
        torch.save(states, out / "model.pt")
    filename = "submission.csv" if mode == "full" else "validation.csv"
    write_submission(out / filename, results["combined"])
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "split.json").write_text(
        json.dumps({"train_ids": train, "val_ids": [] if mode == "full" else query}),
        encoding="utf-8",
    )
    print(out / filename, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["full", "recipe", "shift", "random"], default="full")
    parser.add_argument("--seed", type=int, default=2026, help="外层划分随机种子")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--predict", type=Path, help="重载全量训练的 model.pt 生成提交")
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.predict and args.mode != "full":
        parser.error("--predict 适用于全量模型")
    torch.set_num_threads(4)
    data = Corpus(args.device)
    out = args.output_dir or ROOT / "result" / f"deep_herb_{args.mode}_{args.seed}"
    run(data, args.mode, args.seed, out, args.predict)


if __name__ == "__main__":
    main()
