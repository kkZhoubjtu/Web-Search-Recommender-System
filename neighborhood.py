"""按症状邻域估计每味药的 F1@5 收益，用折外数据训练排序器。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import load_data, load_name_vectors, split_train, write_submission
from metrics import f1_at_5

ROOT = Path(__file__).resolve().parent


def partition(labels, mode, seed):
    """随机划分用于横向比较。药方划分将相同药材集合整体留出。"""
    if mode == 'random':
        return split_train(labels, 0.1, seed)
    if mode == 'full':
        return sorted(labels), []
    rng = np.random.default_rng(seed)
    recipes = {u: tuple(sorted(v)) for u, v in labels.items()}
    held = {r for r in sorted(set(recipes.values())) if rng.random() < 0.2}
    return (sorted(u for u in labels if recipes[u] not in held),
            sorted(u for u in labels if recipes[u] in held))


def inner_folds(train, labels, seed, by_recipe, folds=5):
    rng = np.random.default_rng(seed)
    keys = [tuple(sorted(labels[u])) if by_recipe else u for u in train]
    unique = sorted(set(keys))
    assignment = dict(zip(unique, rng.permutation(len(unique)) % folds))
    fold_ids = np.array([assignment[k] for k in keys])
    users = np.array(train)
    for i in range(folds):
        yield users[fold_ids != i].tolist(), users[fold_ids == i].tolist()


def normalize_rows(values):
    return values / values.sum(1, keepdim=True).clamp_min(1e-12)


class Neighborhood:
    def __init__(self, features, labels, names, num_items, device):
        self.device = device
        self.labels = labels
        self.num_items = num_items
        keys = sorted({tuple(sorted(v)) for v in features.values()})
        index = {k: i for i, k in enumerate(keys)}
        self.row = {u: index[tuple(sorted(v))] for u, v in features.items()}
        matrix = torch.zeros(len(keys), len(names))
        for i, key in enumerate(keys):
            matrix[i, list(key)] = 1
        self.matrix = matrix.to(device)
        self.length = self.matrix.sum(1, keepdim=True)
        names = F.normalize(names.to(device), dim=1)
        self.semantic = names @ names.T

    def groups(self, users):
        return torch.tensor([self.row[u] for u in users], device=self.device).unique(
            sorted=True, return_inverse=True)

    def totals(self, users, rows, inverse):
        # 处方贡献按每命中一味药的实际 F1 增量加权。
        # 在 CPU 依次累计，避免 GPU 原子加法的顺序影响并列候选。
        membership = inverse.cpu().numpy()
        count = np.bincount(membership, minlength=len(rows))[:, None]
        gain = np.zeros((len(rows), self.num_items), dtype=np.float64)
        visits = np.zeros_like(gain)
        for row, u in zip(membership, users):
            items = sorted(self.labels[u])
            gain[row, items] += 2 / (5 + len(items))
            visits[row, items] += 1
        return tuple(torch.as_tensor(a, device=self.device, dtype=torch.float32)
                     for a in (count, gain, visits))

    def extract(self, train, query):
        """只由 train 的处方计算特征。query 仅提供症状和输出行顺序。"""
        rows, groups = self.groups(train)
        qrows, inverse = self.groups(query)
        count, gain, visits = self.totals(train, rows, groups)
        x = self.matrix[rows]
        lengths = self.length[rows]
        prior = gain.sum(0, keepdim=True) / len(train)
        support = x.T @ count
        # 每个症状单独的平滑收益。小样本时向全局和相似名称收缩。
        direct = x.T @ gain
        base = (direct + 12 * prior) / (support + 12)
        affinities = self.semantic * 26
        affinities.fill_diagonal_(-torch.inf)
        affinities[:, support[:, 0] == 0] = -torch.inf
        semantic = affinities.softmax(1) @ base
        single = (direct + 8 * semantic + 4 * prior) / (support + 12)
        exact_count = count.new_zeros(len(self.matrix), 1)
        exact_count[rows] = count
        exact_gain = gain.new_zeros(len(self.matrix), self.num_items)
        exact_gain[rows] = gain
        # 由训练处方中的症状共现建立邻接关系，用于给稀疏症状提供旁证。
        joint = x.T @ (x * count)
        joint.fill_diagonal_(0)
        related = normalize_rows(joint / (support.T + 5).sqrt()) @ base
        related = torch.where(joint.sum(1, keepdim=True) > 0, related, semantic)
        features, candidates, simple = [], [], []
        for batch in qrows.split(256):
            q, size = self.matrix[batch], self.length[batch]
            n = exact_count[batch]
            observed = exact_gain[batch]
            overlap = q @ x.T
            similarity = overlap / (size * lengths.T).sqrt()
            # 两种邻域都排除完整匹配，避免把同一项当作独立证据。
            similarity.masked_fill_(batch[:, None] == rows[None, :], 0)
            avg = q @ single / size
            sem = q @ semantic / size
            graph = q @ related / size
            geo = (q @ single.clamp_min(1e-9).log() / size).exp()
            broad = similarity.square()
            local = similarity.pow(8) / count.T.sqrt()
            broad_mass = broad @ count
            local_mass = local @ count
            mean = (broad @ gain + 4 * avg) / (broad_mass + 4)
            near = (local @ gain + 2 * avg) / (local_mass + 2)
            freq = (local @ visits + 10 * avg) / (local_mass + 2)
            exact = (observed + 4 * near) / (n + 4)
            # 初始排序用于保留候选。完整匹配和局部、语义候选均有进入机会。
            blend = (observed + 5 * avg + 3 * near + 2 * geo) / (n + 10)
            shortlist = torch.maximum(blend, torch.maximum(geo, sem) * 0.5)
            top = shortlist.argsort(dim=1, descending=True, stable=True)[:, :64]
            simple.append(blend.argsort(dim=1, descending=True, stable=True)[:, :5])
            signals = [prior, avg, geo, sem, graph, mean, near, freq / 5, exact, blend,
                       observed / n.clamp_min(1)]
            columns = [s.expand(len(batch), -1).gather(1, top) for s in signals]
            herbs = torch.stack(columns, dim=-1)
            # 强度差异可跨几个数量级，压缩后供共享排序器学习。
            herbs = torch.log1p(1000 * herbs)
            context = torch.cat([size, n, local_mass, broad_mass,
                                 q @ support / size], dim=1).log1p()
            features.append(torch.cat([herbs, context[:, None, :].expand(-1, top.size(1), -1)], dim=2))
            candidates.append(top)
        return torch.cat(features), torch.cat(candidates), inverse, torch.cat(simple)

    def training_examples(self, train, seed, by_recipe):
        examples = []
        for fit, hold in inner_folds(train, self.labels, seed, by_recipe):
            features, ids, inverse, _ = self.extract(fit, hold)
            rows, _ = self.groups(hold)
            _, gains, _ = self.totals(hold, rows, inverse)
            examples.append((features, gains.gather(1, ids)))
        return [torch.cat(parts) for parts in zip(*examples)]


def fit_ranker(features, targets, query, seed):
    # 对每个症状组使用折外累计命中收益作为排序目标。
    # 同一套参数适用于所有药材，避免为罕见药单独拟合分类器。
    torch.manual_seed(seed)
    mean = features.mean((0, 1))
    scale = features.std((0, 1)).clamp_min(0.1)
    train = (features - mean) / scale
    test = (query - mean) / scale
    model = nn.Sequential(nn.Linear(train.size(-1), 32), nn.SiLU(),
                          nn.Linear(32, 1, bias=False)).to(train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.02)
    weight = targets.sum().clamp_min(1e-12)
    for _ in range(100):
        logits = model(train).squeeze(-1)
        loss = -(logits.log_softmax(1) * targets).sum() / weight
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return model(test).squeeze(-1)


def top_five(scores, ids, num_items):
    if not torch.isfinite(scores).all():
        raise ValueError('排序分数含 NaN/Inf')
    full = scores.new_full((len(scores), num_items), -torch.inf)
    full.scatter_(1, ids, scores)
    return full.argsort(dim=1, descending=True, stable=True)[:, :5]


def predictions(choices, inverse, users):
    return dict(zip(users, choices[inverse].cpu().tolist()))


def rank(model, train, query, seed):
    x, ids, inverse, simple = model.extract(train, query)
    scores = []
    output = {'fixed_blend': predictions(simple, inverse, query)}
    for by_recipe, name in [(False, 'record'), (True, 'recipe')]:
        features, targets = model.training_examples(train, seed, by_recipe)
        score = fit_ranker(features, targets, x, seed=42)
        scores.append(score)
        choices = top_five(score, ids, model.num_items)
        output[name] = predictions(choices, inverse, query)
    combined = top_five((scores[0] + scores[1]) / 2, ids, model.num_items)
    output['ensemble'] = predictions(combined, inverse, query)
    return output


def evaluate(model, train, val, results):
    seen = {model.row[u] for u in train}
    novel = [u for u in val if model.row[u] not in seen]
    groups = {'overall': val, 'unseen': novel,
              'seen': [u for u in val if model.row[u] in seen]}
    scores = {}
    for name, pred in results.items():
        scores[name] = {
            key: f1_at_5({u: pred[u] for u in users}, {u: model.labels[u] for u in users})
            for key, users in groups.items() if users
        }
    return {'train_records': len(train), 'validation_records': len(val),
            'unseen_records': len(novel), 'scores': scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['full', 'random', 'recipe'], default='full',
                        help='full 全量提交，random 随机留出 10%%，recipe 整方分组留出约 20%%')
    parser.add_argument('--seed', type=int, default=2026, help='内外层划分种子')
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    out = args.output_dir or ROOT / 'result' / f'neighborhood_{args.mode}_{args.seed}'
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f'{out} 已有结果，请另选 --output-dir')
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    names = load_name_vectors(ROOT / 'features/symptom_bge.npz', symptoms,
                              'symptom_ids', 'symptom_names')
    model = Neighborhood(features, labels, names, len(herbs), args.device)
    train, val = partition(labels, args.mode, args.seed)
    query = val if val else sorted(test)
    print(f'{args.mode} 训练 {len(train)} 条，预测 {len(query)} 条，设备 {args.device}', flush=True)
    results = rank(model, train, query, args.seed)
    report = {'mode': args.mode, 'split_seed': args.seed, 'device': args.device,
              'train_records': len(train), 'query_records': len(query)}
    if val:
        report.update(evaluate(model, train, val, results))
    out.mkdir(parents=True, exist_ok=True)
    output = out / ('validation.csv' if val else 'submission.csv')
    write_submission(output, results['ensemble'])
    if val:
        (out / 'split.json').write_text(json.dumps({'train_ids': train, 'val_ids': val}), encoding='utf-8')
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    print(output)


if __name__ == '__main__':
    main()
