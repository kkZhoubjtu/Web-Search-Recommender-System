"""用本地 Qwen3-4B 计算症状词表与药材词表之间的条件语言模型分数。"""

import csv
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def vocabulary(filename, column):
    with (ROOT / "data" / filename).open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    records.sort(key=lambda r: int(r["item_id" if column == "herb_name" else "symptom_id"]))
    return [r[column] for r in records]


class PrefixTree:
    """所有候选共享问题前缀，各分支只允许关注自身祖先。"""

    def __init__(self, tokenizer, names, device):
        ids = tokenizer(names, add_special_tokens=False)["input_ids"]
        prefixes = sorted({tuple(t[:i]) for t in ids for i in range(len(t))})
        lookup = {t: i for i, t in enumerate(prefixes)}
        self.tokens = torch.tensor([t[-1] for t in prefixes[1:]], device=device)
        self.depth = torch.tensor([len(t) for t in prefixes[1:]], device=device)
        visible = torch.zeros(len(prefixes) - 1, len(prefixes) - 1, dtype=torch.bool)
        for i, p in enumerate(prefixes[1:]):
            for k in range(1, len(p) + 1):
                visible[i, lookup[p[:k]] - 1] = True
        self.visible = visible.to(device)
        self.paths = ids
        edges = [
            (j, lookup[tuple(t[:i])], token) for j, t in enumerate(ids) for i, token in enumerate(t)
        ]
        self.targets, self.nodes, self.next_ids = torch.tensor(edges, device=device).T
        self.num_names = len(names)

    def evaluate(self, model, prompt_ids):
        device = prompt_ids.device
        batch, prefix_len = prompt_ids.shape
        ids = torch.cat([prompt_ids, self.tokens.expand(batch, -1)], dim=1)
        seq = ids.size(1)
        positions = torch.cat(
            [torch.arange(prefix_len, device=device), prefix_len - 1 + self.depth]
        )
        mask = torch.ones((seq, seq), dtype=torch.bool, device=device).tril_()
        mask[prefix_len:, prefix_len:] = self.visible
        attention = torch.zeros((seq, seq), device=device, dtype=model.dtype)
        attention.masked_fill_(~mask, torch.finfo(model.dtype).min)
        hidden = model.model(
            input_ids=ids,
            position_ids=positions[None, :].expand(batch, -1),
            attention_mask=attention[None, None, :, :].expand(batch, 1, -1, -1),
            use_cache=False,
        ).last_hidden_state
        hidden = hidden[:, prefix_len - 1 :].contiguous()
        # 只投影树上用到的位置，分块计算分母以控制显存。
        normalizer = torch.cat(
            [model.lm_head(h).float().logsumexp(-1) for h in hidden.split(64, dim=1)], dim=1
        )
        logits = (hidden[:, self.nodes].float() * model.lm_head.weight[self.next_ids].float()).sum(
            -1
        )
        values = logits - normalizer[:, self.nodes]
        output = torch.zeros(batch, self.num_names, device=device)
        output.index_add_(1, self.targets, values)
        return output

    def check(self, model, tokens, values):
        errors = []
        for j in (0, 22, 45, 83, len(self.paths) - 1):
            path = self.paths[j]
            seq = torch.tensor([tokens + path], device=model.device)
            logits = model(seq, use_cache=False).logits[0, len(tokens) - 1 : -1].float()
            ref = logits.log_softmax(-1)[torch.arange(len(path)), path].sum()
            errors.append(abs(values[j].item() - ref.item()))
        print("Max log-likelihood deviation vs separate sequences", max(errors), flush=True)
        if max(errors) > 0.8:
            raise RuntimeError("Prefix tree attention verification failed")


@torch.inference_mode()
def generate(model, tokenizer, src, dst, reverse=False):
    tree = PrefixTree(tokenizer, dst, model.device)

    def prompt(word):
        if reverse:
            return "中药学复习笔记\n中药名称：" + word + "\n主要功效与应用\n本品常用于治疗"
        return (
            "中医方剂学复习笔记\n主治症状：" + word + "\n常用中药（按出现频率从高到低列出药名）："
        )

    prompts = tokenizer([prompt(w) for w in src], add_special_tokens=False)["input_ids"]
    groups = {}
    for i, ids in enumerate(prompts):
        groups.setdefault(len(ids), []).append(i)
    start = time.perf_counter()
    done = 0
    outputs = torch.empty(len(src), len(dst))
    for group in groups.values():
        for i in range(0, len(group), 4):
            ix = group[i : i + 4]
            ids = torch.tensor([prompts[j] for j in ix], device=model.device)
            z = tree.evaluate(model, ids).cpu()
            if not done:
                tree.check(model, prompts[ix[0]], z[0])
            outputs[ix] = z
            done += len(ix)
            if done % 80 < 4 or done == len(src):
                print(done, len(src), round(time.perf_counter() - start, 1), flush=True)
    return outputs


def main():
    directory = ROOT / "models/Qwen3-4B"
    out = HERE / "semantic"
    out.mkdir(exist_ok=True, parents=True)
    symptoms = vocabulary("symptoms.csv", "symptom_name")
    herbs = vocabulary("items.csv", "herb_name")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": "cuda:0"},
    ).eval()
    for reverse, name in [(False, "forward"), (True, "reverse")]:
        path = out / (name + ".pt")
        if path.exists():
            continue
        scores = (
            generate(model, tokenizer, herbs, symptoms, True).T.contiguous()
            if reverse
            else generate(model, tokenizer, symptoms, herbs)
        )
        if not torch.isfinite(scores).all():
            raise RuntimeError("词表关联分数出现 NaN/Inf")
        temp = path.with_suffix(".tmp")
        torch.save(dict(scores=scores, herbs=herbs, symptoms=symptoms), temp)
        temp.replace(path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
