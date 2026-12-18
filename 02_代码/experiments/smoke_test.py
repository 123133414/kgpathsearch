# -*- coding: utf-8 -*-
"""快速自检：加载图谱，跑少量样例，打印预测与路径。"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig, load_qa
from kgreason.kg import default_data_dir

DATA = default_data_dir()


def main():
    t0 = time.perf_counter()
    kg = KnowledgeGraph.load(os.path.join(DATA, "kb.txt"))
    print("load kg: %.2fs  triples=%d entities=%d rels=%d"
          % (time.perf_counter() - t0, kg.triple_count, len(kg.entities), len(kg.relations)))

    pipe = ReasoningPipeline(kg, SearchConfig())
    pipe.scorer.fit([q for _, q, _ in []])  # 占位：无语料时使用等权
    for hop in ("1", "2", "3"):
        items = load_qa(os.path.join(DATA, "%shop_qa_test.txt" % hop))
        print("\n===== %s-hop =====" % hop)
        for q, topic, gold in items[:3]:
            t = time.perf_counter()
            pred = pipe.answer(q)
            dt = (time.perf_counter() - t) * 1000
            hit = pred.top1 in gold
            print("[%s] %.0fms hit=%s  pred=%r gold=%r" % (hop, dt, hit, pred.top1, gold[:3]))
            print("   q:", q)
            for sk in pred.skeletons:
                print("   skeleton:", sk["text"], "score=%.3f" % sk["score"])
            if pred.paths:
                print("   path:", pred.paths[0].to_dict()["text"])


if __name__ == "__main__":
    main()
