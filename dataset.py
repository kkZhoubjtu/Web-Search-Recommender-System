"""构造每一折的症状图、药材图、二部图及逐味药命中收益。"""

from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import load_data, load_name_vectors, split_train

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class Corpus:
    def __init__(self, device):
        x, y, test, herbs, symptoms = load_data(ROOT / "data")
        self.labels = y
        self.device = device
        self.herbs = herbs
        self.names = symptoms
        self.test = sorted(test)
        self.train = sorted(y)
        self.keys = sorted({tuple(sorted(t)) for t in x.values()})
        index = {k: i for i, k in enumerate(self.keys)}
        self.row = {u: index[tuple(sorted(t))] for u, t in x.items()}
        self.X = torch.zeros(len(index), len(symptoms))
        for i, k in enumerate(self.keys):
            self.X[i, list(k)] = 1
        self.s = load_name_vectors(
            ROOT / "features/symptom_bge.npz", symptoms, "symptom_ids", "symptom_names"
        )
        self.h = load_name_vectors(ROOT / "features/herb_bge.npz", herbs, "item_ids", "herb_names")
        self.knowledge = association(self)

    def split(self, mode, seed):
        if mode == "full":
            return self.train, self.test
        if mode == "random":
            return split_train(self.labels, 0.1, seed)
        rng = np.random.default_rng(seed)
        recipes = {u: tuple(sorted(self.labels[u])) for u in self.train}
        if mode == "recipe":
            hold = {k for k in sorted(set(recipes.values())) if rng.random() < 0.2}
        elif mode == "shift":
            # 只根据公开的症状特征估计边际频率变化；整方分到同一侧。
            sx = self.X.numpy()
            observed = sx[[self.row[u] for u in self.train]]
            target = sx[[self.row[u] for u in self.test]]
            ratio = (target.sum(0) * len(observed) / len(target) + 20) / (observed.sum(0) + 20)
            log_ratio = observed @ np.log(ratio) / observed.sum(1)
            groups = {}
            for i, u in enumerate(self.train):
                groups.setdefault(recipes[u], []).append(i)
            keys = sorted(groups)
            weights = np.array([log_ratio[groups[k]].mean() for k in keys])
            chances = np.clip(0.14 * np.exp(weights * 1.5), 0.03, 0.75)
            hold = {k for k, p in zip(keys, chances) if rng.random() < p}
        else:
            raise ValueError(mode)
        return (
            [u for u in self.train if recipes[u] not in hold],
            [u for u in self.train if recipes[u] in hold],
        )


def centered(v):
    return F.normalize(v - v.mean(0), dim=1)


def norm_graph(c, reg):
    c = c.clone()
    c.fill_diagonal_(0)
    d = (c.sum(1) + reg).rsqrt()
    return c * d[:, None] * d[None, :]


class Fold:
    def __init__(self, data, train, query, *, supervision=False):
        self.data = data
        self.train = train
        self.query = query
        self.tr, inv = torch.tensor([data.row[u] for u in train]).unique(
            sorted=True, return_inverse=True
        )
        self.q, self.inverse = torch.tensor([data.row[u] for u in query]).unique(
            sorted=True, return_inverse=True
        )
        x = data.X[self.tr]
        labels = torch.zeros(len(train), len(data.herbs))
        for i, user in enumerate(train):
            labels[i, sorted(data.labels[user])] = 1
        self.count = inv.bincount().float()[:, None]
        per_hit = 2 / (5 + labels.sum(1, keepdim=True))
        self.gain = torch.zeros(len(x), len(data.herbs)).index_add_(0, inv, labels * per_hit)
        self.freq = torch.zeros_like(self.gain).index_add_(0, inv, labels)
        self.weight = torch.zeros(len(x), 1).index_add_(0, inv, per_hit)
        self.s_graph = norm_graph(x.T @ (x * self.count), 12)
        self.h_graph = norm_graph(labels.T @ labels, 50)
        self.cross = x.T @ self.freq
        self.cross = (
            self.cross
            / ((self.cross.sum(0) + 10)[None, :] * (self.cross.sum(1) + 10)[:, None]).sqrt()
        )
        self.s_vec = centered(data.s)
        self.h_vec = centered(data.h)
        self.x = x
        self.xq = data.X[self.q]
        self.bias = torch.logit((self.gain.sum(0) + 0.15) / (self.weight.sum() + 0.3))
        if supervision:
            truth = torch.zeros(len(query), len(data.herbs))
            for i, u in enumerate(query):
                truth[i, sorted(data.labels[u])] = 1
            self.truth = truth * (2 / (5 + truth.sum(1, keepdim=True)))
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(data.device))


def association(data):
    matrices = []
    for name in ["forward", "reverse"]:
        buf = torch.load(HERE / "semantic" / f"{name}.pt", map_location="cpu", weights_only=True)
        if data.names != buf["symptoms"] or data.herbs != buf["herbs"]:
            raise ValueError("语言模型特征与当前词表顺序不一致")
        raw = buf["scores"].float()
        raw = raw - raw.mean(0, keepdim=True)
        raw = raw - raw.mean(1, keepdim=True)
        z = raw / raw.std().clamp_min(0.01)
        matrices.append(z.clamp(-4, 7))
    return torch.stack(matrices, dim=-1).to(data.device)
