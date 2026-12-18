# -*- coding: utf-8 -*-
"""错误分析与骨架召回诊断。

输出两类信息：
  1. 骨架召回率：gold 答案是否出现在 top-k 候选里（区分"没找到"与"排错序"）；
  2. 错误样例明细：问题、gold、预测、top 骨架，便于人工定位问题。
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig, load_qa
from kgreason.kg import default_data_dir

DATA = default_data_dir()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hop", default="2")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--show", type=int, default=15)
    args = ap.parse_args()

    kg = KnowledgeGraph.load(os.path.join(DATA, "kb.txt"))
    pipe = ReasoningPipeline(kg, SearchConfig())
    items = load_qa(os.path.join(DATA, "%shop_qa_test.txt" % args.hop))
    rng = random.Random(42)
    items = rng.sample(items, args.n)

    recall = {3: 0, 10: 0}
    errors = []
    for q, topic, gold in items:
        gold_set = set(gold)
        pred = pipe.answer(q, top_k=10)
        ranking = [a for a, _ in pred.answers]
        for k in recall:
            if any(a in gold_set for a in ranking[:k]):
                recall[k] += 1
        if pred.top1 not in gold_set:
            errors.append((q, gold, pred))

    n = len(items)
    print("n=%d  recall@3=%.3f  recall@10=%.3f  H@1=%.3f"
          % (n, recall[3] / n, recall[10] / n, 1 - len(errors) / n))

    print("\n--- error samples ---")
    for q, gold, pred in errors[: args.show]:
        print("\nQ: %s" % q)
        print("  gold(%d): %s" % (len(gold), gold[:4]))
        print("  pred:", [a for a, _ in pred.answers[:3]])
        for sk in pred.skeletons:
            print("  sk:", sk["text"], "%.3f" % sk["score"])
        if pred.paths:
            print("  path:", pred.paths[0].to_dict()["text"])


if __name__ == "__main__":
    main()
