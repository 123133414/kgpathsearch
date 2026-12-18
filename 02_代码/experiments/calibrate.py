# -*- coding: utf-8 -*-
"""小样本特征校准：用少量 dev 样本学习答案排序权重。

校准只搜索 4 个排序权重（语义、支持度、枢纽惩罚、类型一致性），
搜索空间为 3^4=81 组，评分为三个跳数档位的平均 Hits@1。
校准用的 dev 样本量与测试集完全隔离，避免调参泄漏。
"""

import argparse
import dataclasses
import itertools
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig, load_qa
from kgreason.kg import default_data_dir

DATA = default_data_dir()

GRID = {
    "w_semantic": [0.6, 1.0, 1.4],
    "w_support": [0.10, 0.35, 0.70],
    "hub_penalty": [0.02, 0.05, 0.12],
    "w_type": [0.15, 0.35, 0.60],
}


def hits_at_1(pred_answers, gold) -> bool:
    return bool(pred_answers) and pred_answers[0][0] in gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-hop", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="calibrated_weights.json")
    args = ap.parse_args()

    kg = KnowledgeGraph.load(os.path.join(DATA, "kb.txt"))
    base_cfg = SearchConfig()
    pipe = ReasoningPipeline(kg, base_cfg)

    # 1) 一次性准备 dev 样本的中间结果（与排序权重无关）
    samples = []
    for hop in ("1", "2", "3"):
        items = load_qa(os.path.join(DATA, "%shop_qa_dev.txt" % hop))
        rng = random.Random(args.seed)
        for q, topic, gold in rng.sample(items, args.per_hop):
            prep = pipe.prepare(q)
            if not prep.blocked:
                samples.append((hop, prep, set(gold)))
    print("calibration samples:", len(samples))

    # 2) 网格搜索
    best = None
    results = []
    for combo in itertools.product(*GRID.values()):
        cfg = dataclasses.replace(base_cfg, **dict(zip(GRID.keys(), combo)))
        per_hop = {"1": [0, 0], "2": [0, 0], "3": [0, 0]}
        for hop, prep, gold in samples:
            answers = pipe.rank(prep, top_k=1, cfg=cfg)
            ok = hits_at_1(answers, gold)
            per_hop[hop][0] += 1 if ok else 0
            per_hop[hop][1] += 1
        scores = {h: v[0] / max(1, v[1]) for h, v in per_hop.items()}
        mean = sum(scores.values()) / 3
        results.append((mean, dict(zip(GRID.keys(), combo)), scores))
        if best is None or mean > best[0]:
            best = (mean, dict(zip(GRID.keys(), combo)), scores)

    results.sort(key=lambda r: -r[0])
    print("\n--- top5 weight settings (dev) ---")
    for mean, params, scores in results[:5]:
        print("  mean=%.4f  %s  per-hop=%s"
              % (mean, params, {k: round(v, 4) for k, v in scores.items()}))

    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump({"best": best[1], "dev_mean_hits1": best[0],
                   "dev_per_hop": best[2], "top5": results[:5]},
                  fp, ensure_ascii=False, indent=2)
    print("\nbest weights ->", args.out, best[1])


if __name__ == "__main__":
    main()
