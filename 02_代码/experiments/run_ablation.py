# -*- coding: utf-8 -*-
"""消融实验：逐项移除语义引导 / MCTS / GA，观察三档跳数的性能变化。

用法： python run_ablation.py --n 300
结果写入 results/ablation.json 并打印 Markdown 表格。
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig, load_qa
from kgreason.kg import default_data_dir
from run_eval import evaluate

DATA = default_data_dir()


def configs():
    base = SearchConfig()
    def variant(**kw):
        cfg = SearchConfig()
        for k, v in kw.items():
            setattr(cfg, k, v)
        return cfg
    return [
        ("完整框架 (Ours)", base),
        ("w/o 语义引导", variant(use_semantic=False)),
        ("w/o MCTS", variant(use_mcts=False)),
        ("w/o GA", variant(use_ga=False)),
        ("仅语义单跳基线", variant(use_mcts=False, use_ga=False, max_hop=1)),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    kg = KnowledgeGraph.load(os.path.join(DATA, "kb.txt"))
    datasets = {}
    for hop in ("1", "2", "3"):
        items = load_qa(os.path.join(DATA, "%shop_qa_test.txt" % hop))
        if args.n < len(items):
            items = random.Random(args.seed).sample(items, args.n)
        datasets[hop] = items

    table = []
    for name, cfg in configs():
        pipe = ReasoningPipeline(kg, cfg)
        row = {"name": name, "hops": {}}
        for hop, items in datasets.items():
            res = evaluate(pipe, items)
            row["hops"][hop] = res
        table.append(row)
        print("%-18s H@1: %s" % (name, "  ".join(
            "%s-hop=%.4f" % (h, row["hops"][h]["hits@1"]) for h in ("1", "2", "3"))))

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ablation.json"), "w", encoding="utf-8") as fp:
        json.dump({"n": args.n, "table": table}, fp, ensure_ascii=False, indent=2)

    print("\n| 方法 | 1-hop H@1 | 2-hop H@1 | 3-hop H@1 | 平均 |")
    print("| --- | --- | --- | --- | --- |")
    for row in table:
        vals = [row["hops"][h]["hits@1"] for h in ("1", "2", "3")]
        print("| %s | %.4f | %.4f | %.4f | %.4f |"
              % (row["name"], vals[0], vals[1], vals[2], sum(vals) / 3))


if __name__ == "__main__":
    main()
