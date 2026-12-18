# -*- coding: utf-8 -*-
"""补充实验：小样本校准的增益、不可回答问题的拒答率、推理效率。

用法： python run_extra.py --n 400
"""

import argparse
import dataclasses
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig, load_qa
from kgreason.kg import default_data_dir
from run_eval import evaluate

DATA = default_data_dir()

# 校准前的人工默认权重（未经 dev 搜索）
UNCALIBRATED = dict(w_semantic=1.0, w_support=0.35, hub_penalty=0.05, w_type=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fake", type=int, default=200)
    args = ap.parse_args()

    kg = KnowledgeGraph.load(os.path.join(DATA, "kb.txt"))
    calibrated = SearchConfig()
    uncal = dataclasses.replace(calibrated, **UNCALIBRATED)

    result = {}

    print("=== 校准前后对比（测试集抽样 %d）===" % args.n)
    rows = []
    for name, cfg in (("校准前(人工权重)", uncal), ("校准后(dev小样本)", calibrated)):
        pipe = ReasoningPipeline(kg, cfg)
        row = {"name": name, "hops": {}}
        for hop in ("1", "2", "3"):
            items = load_qa(os.path.join(DATA, "%shop_qa_test.txt" % hop))
            if args.n < len(items):
                items = random.Random(args.seed).sample(items, args.n)
            row["hops"][hop] = evaluate(pipe, items)
        rows.append(row)
        print("  %-14s H@1: 1-hop=%.4f 2-hop=%.4f 3-hop=%.4f"
              % (name, *(row["hops"][h]["hits@1"] for h in ("1", "2", "3"))))
    result["calibration"] = rows

    # 拒答实验：构造知识图谱中不存在的主题实体
    print("\n=== 不可回答问题的拒答率 ===")
    pipe = ReasoningPipeline(kg, calibrated)
    items = load_qa(os.path.join(DATA, "2hop_qa_test.txt"))
    rng = random.Random(args.seed)
    fabricated = []
    for _ in range(args.fake):
        q, topic, gold = rng.choice(items)
        fake_topic = topic + " Qzx"        # 保证不在图谱中
        fabricated.append((q.replace("[" + topic + "]", "[" + fake_topic + "]"), fake_topic, gold))
    refused = sum(1 for q, _, _ in fabricated if pipe.answer(q).blocked)
    print("  虚构实体问题 %d 条，拒答 %d 条，拒答率=%.4f"
          % (args.fake, refused, refused / args.fake))
    result["refusal"] = {"n": args.fake, "refused": refused,
                         "rate": refused / args.fake}

    # 效率：单次推理延迟与骨架搜索规模
    print("\n=== 推理效率 ===")
    lat = []
    n_sk = []
    for hop in ("1", "2", "3"):
        items_h = load_qa(os.path.join(DATA, "%shop_qa_test.txt" % hop))[:150]
        for q, _, _ in items_h:
            t0 = time.perf_counter()
            pred = pipe.answer(q)
            lat.append((time.perf_counter() - t0) * 1000)
            n_sk.append(len(pred.skeletons))
    lat.sort()
    eff = {
        "mean_ms": sum(lat) / len(lat),
        "p50_ms": lat[len(lat) // 2],
        "p95_ms": lat[int(len(lat) * 0.95)],
        "max_ms": lat[-1],
        "mean_skeletons": sum(n_sk) / len(n_sk),
        "qps_single_core": 1000.0 / (sum(lat) / len(lat)),
    }
    print("  平均 %.2fms  P50 %.2fms  P95 %.2fms  最大 %.2fms  平均骨架数 %.2f  单核 QPS≈%.0f"
          % (eff["mean_ms"], eff["p50_ms"], eff["p95_ms"], eff["max_ms"],
             eff["mean_skeletons"], eff["qps_single_core"]))
    result["efficiency"] = eff

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "extra.json"), "w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
    print("\nsaved -> results/extra.json")


if __name__ == "__main__":
    main()
