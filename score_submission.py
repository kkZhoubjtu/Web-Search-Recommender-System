"""用真实用药标签直接给已有预测 CSV 评分。"""
import argparse
import csv
import json
from pathlib import Path

from metrics import f1_at_5


ROOT = Path(__file__).resolve().parent


def read_items(path, *, predictions):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames == ['user_id', 'item_ids']:
            grouped = True
        elif not predictions and reader.fieldnames == ['user_id', 'item_id']:
            grouped = False
        else:
            expected = 'user_id,item_ids' if predictions else 'user_id,item_id 或 user_id,item_ids'
            raise ValueError(f'{path.name} 需要表头 {expected}，实际为 {reader.fieldnames}')
        records = {}
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError('列数错误')
                uid = int(row['user_id'])
                if grouped:
                    items = json.loads(row['item_ids'])
                    if not isinstance(items, list) or not items or any(type(i) is not int or i < 0 for i in items):
                        raise ValueError('item_ids 需要非空的非负整数数组')
                    if uid in records or len(items) != len(set(items)):
                        raise ValueError('记录或药品重复')
                    if predictions and len(items) != 5:
                        raise ValueError('每条预测必须包含 5 味药')
                    records[uid] = items
                else:
                    item = int(row['item_id'])
                    items = records.setdefault(uid, set())
                    if item < 0 or item in items:
                        raise ValueError('非法或重复的真实药品 ID')
                    items.add(item)
            except ValueError as exc:
                raise ValueError(f'{path.name} 第 {reader.line_num} 行：{exc}') from exc
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred', type=Path, default=ROOT / 'result/submission.csv')
    parser.add_argument('--truth', type=Path, required=True, help='真实处方 CSV，每条记录保留全部真实用药')
    args = parser.parse_args()
    try:
        predictions = read_items(args.pred, predictions=True)
        truth = read_items(args.truth, predictions=False)
        missing = predictions.keys() - truth.keys()
        extra = truth.keys() - predictions.keys()
        if missing or extra:
            raise ValueError(f'记录不对应：{len(missing)} 条预测缺少真实标签，'
                             f'{len(extra)} 条真实记录缺少预测。请提供同一批记录。')
        score = f1_at_5(predictions, truth)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f'无法评分：{exc}\n')
    print(f'记录数={len(predictions)}  F1@5={score:.8f}')


if __name__ == '__main__':
    main()
