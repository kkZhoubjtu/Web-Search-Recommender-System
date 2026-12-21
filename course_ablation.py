"""Reproduce the two final ablations and optionally score saved reranker predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import compare
from .dataset import ROOT, Corpus
from metrics import f1_at_5
from neighborhood import Neighborhood
from score_submission import read_items


def paired_cluster_interval(data, before, after):
    """Resample entire symptom sets, retaining the macro average over records."""
    totals = {}
    # Insertion order fixes the mapping between generated indices and clusters.
    for uid in sorted(before):
        truth = data.labels[uid]
        key = data.row[uid]
        group = totals.setdefault(key, [0, 0.0])
        old_hits = len(truth.intersection(before[uid]))
        new_hits = len(truth.intersection(after[uid]))
        group[0] += 1
        group[1] += 2 * (new_hits - old_hits) / (5 + len(truth))

    clusters = np.array(list(totals.values()), dtype=np.float64)
    rng = np.random.default_rng(203)
    estimates = []
    for _ in range(20):
        indices = rng.integers(len(clusters), size=(200, len(clusters)))
        sampled = clusters[indices].sum(axis=1)
        estimates.extend(sampled[:, 1] / sampled[:, 0])
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result/course_ablation")
    parser.add_argument("--rerank-dir", type=Path, default=ROOT / "result",
                        help="Parent of the deep_rerank_<mode>_<seed> validation folders")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = Corpus("cuda" if torch.cuda.is_available() else "cpu")
    reference = Neighborhood({u: data.keys[i] for u, i in data.row.items()},
                             data.labels, data.s, len(data.herbs), data.device)
    results = {}
    for mode, seed in [("recipe", 7123), ("shift", 2231)]:
        name = f"{mode}_{seed}"
        folder = args.output_dir / name
        score = compare(data, reference, mode, seed, folder)
        score["neighborhood"] = score.pop("old")
        score["combined_minus_neighborhood"] = score.pop("gain")
        reranked = args.rerank_dir / f"deep_rerank_{name}"
        if (reranked / "validation.csv").is_file():
            fresh = read_items(folder / "validation.csv", predictions=True)
            original = read_items(reranked / "first_stage.csv", predictions=True)
            if fresh != original:
                raise ValueError(f"{name}: first-stage rankings differ from the saved rerank run")
            final = read_items(reranked / "validation.csv", predictions=True)
            score["rerank"] = f1_at_5(final, {u: data.labels[u] for u in fresh})
            score["rerank_minus_combined"] = score["rerank"] - score["combined"]
            score["first_stage_identical"] = True
            score["symptom_cluster_bootstrap_95pct"] = paired_cluster_interval(
                data, fresh, final
            )
        else:
            print(f"{name}: no validation.csv in {reranked}, skipping rerank and bootstrap")
        results[name] = score
        print(name, score, flush=True)
    path = args.output_dir / "ablation.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
