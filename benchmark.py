"""用同一外层划分比较两种方法，复算各折提交的逐记录 F1@5。"""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from .dataset import ROOT, Corpus
from .train import run
from metrics import f1_at_5
from neighborhood import Neighborhood, rank
from score_submission import read_items


SPLITS = {"shift": (2026, 31415, 84), "recipe": (2026, 43, 811), "random": (2026, 43)}


def compare(data, previous, mode, seed, folder):
    train, val = data.split(mode, seed)
    if set(train).intersection(val) or set(train).union(val) != data.labels.keys():
        raise ValueError("训练验证划分不完整")
    if mode != "random":
        seen = {frozenset(data.labels[u]) for u in train}
        if any(frozenset(data.labels[u]) in seen for u in val):
            raise ValueError("同一完整药方出现在划分的两侧")

    # 允许从已完成的验证折继续。更改算法后使用新目录。
    if not (folder / "report.json").is_file():
        run(data, mode, seed, folder)
    split = json.loads((folder / "split.json").read_text())
    if split != {"train_ids": train, "val_ids": val}:
        raise ValueError(f"划分与输出目录不符 {folder}")
    scores = json.loads((folder / "report.json").read_text())["scores"]["all"]
    predictions = read_items(folder / "validation.csv", predictions=True)
    truth = {u: data.labels[u] for u in val}
    current = f1_at_5(predictions, truth)
    if abs(current - scores["combined"]) > 1e-10:
        raise ValueError("验证文件和日志的指标不一致")
    reference = rank(previous, train, val, seed)["ensemble"]
    old = f1_at_5(reference, truth)
    return {
        "seed": seed,
        "records": len(val),
        "old": old,
        "combined": current,
        "graph": scores["graph"],
        "edge": scores["edge"],
        "gain": current - old,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result/deep_herb_evaluation")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = Corpus("cuda" if torch.cuda.is_available() else "cpu")
    previous = Neighborhood(
        {u: data.keys[i] for u, i in data.row.items()}, data.labels,
        data.s, len(data.herbs), data.device
    )
    report = {}
    for mode, seeds in SPLITS.items():
        runs = []
        for seed in seeds:
            folder = args.output_dir / f"{mode}_{seed}"
            record = compare(data, previous, mode, seed, folder)
            runs.append(record)
            print(mode, record, flush=True)
        averages = {key: mean(r[key] for r in runs)
                    for key in ("old", "combined", "gain", "graph", "edge")}
        report[mode] = {"runs": runs, "mean": averages}
    path = args.output_dir / "comparison.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
