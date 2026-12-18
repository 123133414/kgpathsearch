# -*- coding: utf-8 -*-
"""批量评测：在 MetaQA 测试集上计算 Hits@1 / Hits@3 / Hits@10 / MRR。

用法示例：
    python run_eval.py --hop 2 --n 300
    python run_eval.py --hop all --n 300 --out results/base.json
    python run_eval.py --hop 2 --n 300 --no-mcts --no-ga      # 消融
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig, load_qa
from kgreason.kg import default_data_dir

DATA = default_data_dir()


def evaluate(pipe, items, limit=None):
    hits = {1: 0, 3: 0, 10: 0}
    mrr = 0.0
    latencies = []
    blocked = 0
    total = 0
    for q, topic, gold in items[:limit]:
        gold_set = set(gold)
        t0 = time.perf_counter()
        pred = pipe.answer(q, top_k=10)
        latencies.append((time.perf_counter() - t0) * 1000)
        total += 1
        if pred.blocked or not pred.answers:
            blocked += 1
            continue
        ranking = [a for a, _ in pred.answers]
        for k in hits:
            if any(a in gold_set for a in ranking[:k]):
                hits[k] += 1
        for rank, ans in enumerate(ranking, start=1):
            if ans in gold_set:
                mrr += 1.0 / rank
                break
    return {
        "n": total,
        "hits@1": hits[1] / max(1, total),
        "hits@3": hits[3] / max(1, total),
        "hits@10": hits[10] / max(1, total),
        "mrr": mrr / max(1, total),
        "blocked_rate": blocked / max(1, total),
        "latency_ms": sum(latencies) / max(1, len(latencies)),
        "latency_p95_ms": sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0.0,
    }


def build_config(args):
    cfg = SearchConfig()
    if args.no_semantic:
        cfg.use_semantic = False
    if args.no_mcts:
        cfg.use_mcts = False
    if args.no_ga:
        cfg.use_ga = False
    if args.no_calibration:
        cfg.use_calibration = False
    if args.seed is not None:
        cfg.max_hop = args.max_hop
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hop", default="2", help="1 / 2 / 3 / all")
    ap.add_argument("--n", type=int, default=300, help="每个 hop 抽样条数，0 表示全量")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-hop", type=int, default=3)
    ap.add_argument("--no-semantic", action="store_true")
    ap.add_argument("--no-mcts", action="store_true")
    ap.add_argument("--no-ga", action="store_true")
    ap.add_argument("--no-calibration", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = build_config(args)
    t0 = time.perf_counter()
    kg = KnowledgeGraph.load(os.path.join(DATA, "kb.txt"))
    pipe = ReasoningPipeline(kg, cfg)
    print("KG loaded in %.2fs (triples=%d)" % (time.perf_counter() - t0, kg.triple_count))

    hops = ["1", "2", "3"] if args.hop == "all" else [args.hop]
    results = {}
    for hop in hops:
        items = load_qa(os.path.join(DATA, "%shop_qa_test.txt" % hop))
        if args.n and args.n < len(items):
            rng = random.Random(args.seed)
            items = rng.sample(items, args.n)
        t0 = time.perf_counter()
        res = evaluate(pipe, items)
        res["wall_sec"] = time.perf_counter() - t0
        results[hop + "-hop"] = res
        print("[%s-hop] n=%d  H@1=%.4f  H@3=%.4f  H@10=%.4f  MRR=%.4f  "
              "blocked=%.3f  %.1fms/q  %.0fs"
              % (hop, res["n"], res["hits@1"], res["hits@3"], res["hits@10"],
                 res["mrr"], res["blocked_rate"], res["latency_ms"], res["wall_sec"]))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True) if os.path.dirname(args.out) else None
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump({"config": cfg.describe(), "results": results}, fp,
                      ensure_ascii=False, indent=2)
        print("saved ->", args.out)


if __name__ == "__main__":
    main()
