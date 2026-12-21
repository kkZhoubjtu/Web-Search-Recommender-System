"""多图集合编码器及逐药门控网络。"""

import torch
from torch import nn
from torch.nn import functional as F


class SetGraph(nn.Module):
    """共享症状和药材表示，在三种关系上传播后，对完整集合进行非线性变换。"""

    def __init__(self, fold, dim=128):
        super().__init__()
        self.fold = fold
        self.sym = nn.Parameter(torch.randn(fold.s_vec.size(0), dim) * 0.1)
        self.herb = nn.Parameter(torch.randn(fold.h_vec.size(0), dim) * 0.1)
        self.sproj = nn.Linear(fold.s_vec.shape[1], dim, bias=False)
        self.hproj = nn.Linear(fold.h_vec.shape[1], dim, bias=False)
        self.context = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(dim * 2, dim),
        )
        self.drop = nn.Dropout(0.35)
        self.bias = nn.Parameter(fold.bias.clone())

    def forward(self, x):
        f = self.fold
        s = self.sym + 0.75 * self.sproj(f.s_vec)
        h = self.herb + 0.75 * self.hproj(f.h_vec)
        s, h = (
            s + 0.5 * (f.s_graph @ s) + 0.25 * (f.cross @ h),
            h + 0.5 * (f.h_graph @ h) + 0.25 * (f.cross.T @ s),
        )
        pooled = (x @ s) / x.sum(1, keepdim=True).pow(0.75)
        hidden = pooled + 0.35 * self.context(pooled)
        return self.drop(hidden) @ h.T + self.bias


def build_features(f, max_items, train_query=False):
    # 同一支持集上的症状-药材边信号，药材频率总是按训练处方统计。
    x, q = f.x, f.xq
    count, gain, freq = f.count, f.gain, f.freq
    size = x.sum(1, keepdim=True)
    qsize = q.sum(1, keepdim=True)
    n = x.T @ count
    rate = freq.sum(0, keepdim=True) / count.sum()
    prior = gain.sum(0, keepdim=True) / count.sum()
    prior_all = prior.expand(len(n), -1)
    obs = x.T @ gain
    soft = (obs + 12 * prior) / (n + 12)
    raw = (x.T @ freq + 12 * rate) / (n + 12)
    singles = x.T * (size.T == 1)
    multi = x.T * (size.T > 1)
    single_n = singles @ count
    solo = (singles @ gain + 5 * prior) / (single_n + 5)
    joint = (multi @ gain + 5 * prior) / (multi @ count + 5)
    # 按名称、共现关系、关联处方分布分别传递一次消息。
    affinity = f.s_vec @ f.s_vec.T
    affinity.fill_diagonal_(-torch.inf)
    affinity[:, n.flatten() == 0] = -torch.inf
    semantic = (affinity * 12).softmax(1) @ soft
    cooccur = (f.s_graph @ soft + 0.05 * prior) / (f.s_graph.sum(1, keepdim=True) + 0.05)

    def mix(matrix, values):
        return matrix @ values / matrix.sum(1, keepdim=True).clamp_min(0.001)

    herb = mix(f.h_graph, soft.T).T
    related = F.normalize((soft - prior) / (prior + 0.001).sqrt(), dim=1)
    corr = (related @ related.T).clamp_min(0).pow(3)
    corr.fill_diagonal_(0)
    neighbor = mix(corr, soft)
    edge = [
        prior_all,
        soft,
        raw / 5,
        solo,
        joint,
        semantic,
        cooccur,
        herb,
        neighbor,
        obs,
        n.expand_as(obs),
        single_n.expand_as(obs),
    ]
    factors = [1000] * 9 + [4, 1, 1]
    edge = torch.stack([torch.log1p(v * k) for v, k in zip(edge, factors)], -1)
    # Qwen 仅提供词表文字之间的关联，不依赖任何折的用药记录。
    z = f.data.knowledge
    profile = F.normalize(z.clamp_min(0).flatten(1), dim=1)
    a = profile @ profile.T
    a.fill_diagonal_(-torch.inf)
    a[:, n.flatten() == 0] = -torch.inf
    transferred = (a * 22).softmax(1) @ soft
    boost = prior_all * (0.42 * z.mean(-1)).exp()
    edge = torch.cat(
        [
            edge,
            z,
            torch.log1p(1000 * transferred).unsqueeze(-1),
            torch.log1p(1000 * boost).unsqueeze(-1),
        ],
        -1,
    )
    # 对查询中的所有症状计算覆盖情况，并从严格邻域抽取支持信息。
    exact_count = count.new_zeros(len(f.data.keys), 1)
    exact_count[f.tr] = count
    exact_count = exact_count[f.q]

    def lookup(values):
        t = values.new_zeros(len(f.data.keys), values.size(1))
        t[f.tr] = values
        return t[f.q]

    exact = lookup(gain)
    visits = lookup(freq)
    overlap = q @ x.T
    sim = overlap / (size.T * qsize).sqrt()
    sim.masked_fill_(f.q[:, None] == f.tr[None, :], 0)
    k = sim.pow(6) / count.T.sqrt()
    support = k @ count
    smooth = (k @ gain + 2 * prior) / (support + 2)
    avg = (q @ soft) / qsize
    sel = torch.maximum(
        (exact + 4 * avg + 2 * smooth) / (exact_count + 6), 0.4 * (q @ semantic / qsize)
    )
    candidates = sel.argsort(dim=1, descending=True, stable=True)[:, :max_items]
    # 对每个候选药读取该症状组合的整体统计。
    residuals = [
        prior.expand_as(exact),
        avg,
        smooth,
        (exact + prior * 4) / (exact_count + 4),
        (visits + rate * 4) / (exact_count + 4) / 5,
        exact,
        qsize,
        exact_count,
        support,
        q @ n / qsize,
    ]
    factors = [1000] * 5 + [5, 1, 1, 1, 1]
    joint_features = torch.stack(
        [
            torch.log1p(k * v.expand_as(exact).gather(1, candidates))
            for k, v in zip(factors, residuals)
        ],
        -1,
    )
    width = int(qsize.max().item())
    positions = q.topk(width, dim=1).indices
    mask = q.gather(1, positions) > 0
    if train_query:
        labels = f.truth.new_zeros(len(q), len(f.data.herbs))
        labels.index_add_(0, f.inverse, f.truth)
        targets = labels.gather(1, candidates)
    else:
        targets = None
    return edge, joint_features, positions, mask, candidates, targets


class EdgePool(nn.Module):
    def __init__(self, edge_dim, joint_dim, hidden=32):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 16),
        )
        self.output = nn.Sequential(
            nn.Linear(joint_dim + 16, 48),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1, bias=False),
        )

    def forward(self, features, batch):
        edges, joint, positions, mask, ids, _ = features
        valid = mask[batch]
        row, col = valid.nonzero(as_tuple=True)
        # 只展开有效症状。每个症状-药材对同时产生证据和门控。
        h = self.encode(edges[positions[batch][row, col, None], ids[batch][row]])
        value, log_gate = h.chunk(2, -1)
        gate = log_gate.sigmoid()
        shape = (len(batch), ids.size(1), value.size(2))
        weighted = value.new_zeros(shape).index_add_(0, row, value * gate)
        mass = value.new_zeros(shape).index_add_(0, row, gate).clamp_min(1e-5)
        pooled = torch.cat([weighted / mass, mass.log1p(), joint[batch]], -1)
        return self.output(pooled).squeeze(-1)
