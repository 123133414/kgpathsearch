# -*- coding: utf-8 -*-
"""抓取 H@1 未命中的真实样例，供论文错误分析章节引用。

用法：
    python dump_errors.py --hop 3 --n 500 --show 6
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig
from kgreason.kg import default_data_dir, load_qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hop", type=int, default=3)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--show", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import random

    kg = KnowledgeGraph.load(os.path.join(default_data_dir(), "kb.txt"))
    pipe = ReasoningPipeline(kg, SearchConfig())
    qa = load_qa(os.path.join(default_data_dir(), f"{args.hop}hop_qa_test.txt"))
    rng = random.Random(args.seed)
    sample = rng.sample(qa, min(args.n, len(qa)))

    wrong, total = [], 0
    top5_hit_in_wrong = 0
    for question, topic, gold in sample:
        pred = pipe.answer(question, top_k=5)
        total += 1
        names = [a for a, _ in pred.answers]
        gold_set = set(gold)
        if pred.blocked or not names or names[0] not in gold_set:
            wrong.append((question, sorted(gold_set), names, pred.blocked))
            if gold_set & set(names):
                top5_hit_in_wrong += 1
    print(f"{args.hop}-hop: wrong {len(wrong)}/{total} = {len(wrong)/total:.4f}")
    print("  错例中 Top-5 已含正确实体的比例 = "
          f"{top5_hit_in_wrong}/{len(wrong)} = {top5_hit_in_wrong / max(1, len(wrong)):.4f}")
    for i, (q, gold, pred, blocked) in enumerate(wrong[: args.show], 1):
        print(f"\n[{i}] {q}")
        print(f"    gold({len(gold)}) = {gold[:6]}{' ...' if len(gold) > 6 else ''}")
        print(f"    pred = {pred}  blocked={blocked}")


if __name__ == "__main__":
    main()
