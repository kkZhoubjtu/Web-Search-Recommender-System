"""Top-20 Transformer reranking with strictly out-of-fold supervision."""

import argparse
import hashlib
import json
from pathlib import Path

from .train import ROOT, resource_hashes, snapshot, update
from .rerank_features import BASE_MODEL, candidate_data, oof_data
from .dataset import Corpus
from data import write_submission
from metrics import f1_at_5
from score_submission import read_items
import torch
from torch import nn
from torch.nn import functional as F


class CandidateTransformer(nn.Module):
    """Permutation-equivariant herb reranker with an additive co-occurrence bias."""

    def __init__(self, width, dim=32, heads=4):
        super().__init__()
        self.heads = heads
        self.project = nn.Linear(width, dim)
        self.pre = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.bias = nn.Parameter(torch.linspace(-0.5, 0.5, heads))
        self.mix = nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(dim * 2, dim),
        )
        self.delta = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.delta.weight)

    def forward(self, x, pair):
        b, n, _ = x.shape
        feat = self.project(x)
        qkv = self.qkv(self.pre(feat)).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        bias = pair[:, None] * self.bias[None, :, None, None]
        context = F.scaled_dot_product_attention(*qkv.unbind(0), attn_mask=bias)
        feat = feat + self.mix(context.transpose(1, 2).reshape(b, n, -1))
        raw = self.delta(feat + self.ff(feat)).squeeze(2)
        return raw - raw.mean(1, keepdim=True)


SEEDS = (17, 91, 122)
STEPS = (20, 40, 60, 80, 100)
STRENGTH = 1.0


def normalize(x, mean, scale):
    return ((x - mean) / scale).clamp(-4, 4)


def fit(examples):
    x, target, base = examples["x"], examples["target"], examples["base"]
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.05)
    inputs = normalize(x, mean, scale)
    states = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = CandidateTransformer(inputs.size(-1)).to(x.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.003, weight_decay=0.04, fused=x.is_cuda
        )
        for step in range(1, max(STEPS) + 1):
            idx = torch.randint(len(inputs), (512,), device=x.device)
            delta = model(inputs[idx], examples["pair"][idx])
            scores = base[idx] + delta
            # 每组候选的监督为折外处方累计 F1 收益。惩罚过大的排序修改。
            weights = target[idx]
            loss = -(weights * scores.log_softmax(1)).sum() / weights.sum().clamp_min(1)
            loss = loss + 0.15 * delta.square().mean()
            update(model, optimizer, loss)
            if step in STEPS:
                states.append(snapshot(model))
    return {
        "mean": mean.cpu(),
        "scale": scale.cpu(),
        "states": states,
        "strength": STRENGTH,
        "seeds": list(SEEDS),
        "steps": list(STEPS),
    }


@torch.no_grad()
def rerank(query, checkpoint):
    x = query["x"]
    inputs = normalize(x, checkpoint["mean"].to(x.device), checkpoint["scale"].to(x.device))
    model = CandidateTransformer(inputs.size(-1)).to(x.device).eval()
    corrections = []
    for state in checkpoint["states"]:
        model.load_state_dict(state)
        corrections.append(model(inputs, query["pair"]))
    scores = query["base"] + checkpoint["strength"] * torch.stack(corrections).mean(0)
    if not torch.isfinite(scores).all():
        raise ValueError("重排分数含 NaN/Inf")
    ids = query["ids"]
    by_id = ids.argsort(dim=1)
    order = scores.gather(1, by_id).argsort(dim=1, descending=True, stable=True)
    new = ids.gather(1, by_id.gather(1, order[:, :5]))
    users = query["users"].tolist()

    def expand(items):
        return dict(zip(users, items[query["inverse"]].tolist()))

    return expand(ids[:, :5]), expand(new)


def summarize(data, original, updated, full):
    users = sorted(updated)
    if original.keys() != updated.keys() or any(
        len(set(v)) != 5 or min(v) < 0 or max(v) >= len(data.herbs) for v in updated.values()
    ):
        raise ValueError("非法 Top-5 或缺失记录")
    swaps = [len(set(original[u]) - set(updated[u])) for u in users]
    result = {
        "records": len(users),
        "changed": sum(s > 0 for s in swaps),
        "swaps": sum(swaps),
        "one_swap": sum(s == 1 for s in swaps),
    }
    if full:
        reference = read_items(BASE_MODEL.with_name("submission.csv"), predictions=True)
        if reference != original or set(users) != set(data.test):
            raise ValueError("第一阶段结果或测试 ID 与已提交版本不符")
    else:
        truth = {u: data.labels[u] for u in users}
        before = f1_at_5(original, truth)
        after = f1_at_5(updated, truth)
        delta = [
            len(truth[u].intersection(updated[u])) - len(truth[u].intersection(original[u]))
            for u in users
        ]
        result.update(
            before=before,
            after=after,
            change=after - before,
            improved=sum(n > 0 for n in delta),
            worsened=sum(n < 0 for n in delta),
        )
    return result


def base_hash():
    return hashlib.sha256(BASE_MODEL.read_bytes()).hexdigest()


def run(data, mode, seed, out, predict=None):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"请指定空的输出目录，当前路径已有内容 {out}")
    train, users = data.split(mode, seed)
    full = mode == "full"
    if predict:
        if not full:
            raise ValueError("重载仅用于全量推理")
        state = torch.load(predict, map_location="cpu", weights_only=True)
        if state["base_hash"] != base_hash() or state["resources"] != resource_hashes():
            raise ValueError("权重所对应的第一阶段模型或数据版本已变化")
    else:
        state = fit(oof_data(data, train))
        if full:
            state.update(base_hash=base_hash(), resources=resource_hashes())
    query = candidate_data(data, train, users, full)
    original, updated = rerank(query, state)
    report = summarize(data, original, updated, full)
    report.update(mode=mode, seed=seed, strength=state["strength"])
    out.mkdir(parents=True, exist_ok=True)
    if full and not predict:
        torch.save(state, out / "reranker.pt")
    if not full:
        write_submission(out / "first_stage.csv", original)
    write_submission(out / ("submission.csv" if full else "validation.csv"), updated)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["recipe", "shift", "random", "full"], default="full")
    parser.add_argument("--seed", type=int, default=2026, help="外层验证划分种子")
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = Corpus(args.device)
    out = args.output_dir or ROOT / "result" / f"deep_rerank_{args.mode}_{args.seed}"
    run(data, args.mode, args.seed, out, args.predict)


if __name__ == "__main__":
    main()
