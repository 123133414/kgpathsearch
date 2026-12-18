# -*- coding: utf-8 -*-
"""骨架搜索调试：打印单个问题的候选动作、MCTS/GA 骨架排名与得分明细。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig, load_qa
from kgreason.kg import default_data_dir
from kgreason.pipeline import question_without_topic

DATA = default_data_dir()
QUERY = sys.argv[1] if len(sys.argv) > 1 else "2:0"


def main():
    hop, idx = QUERY.split(":")
    kg = KnowledgeGraph.load(os.path.join(DATA, "kb.txt"))
    pipe = ReasoningPipeline(kg, SearchConfig())
    items = load_qa(os.path.join(DATA, "%shop_qa_test.txt" % hop))
    q, topic, gold = items[int(idx)]
    plain = question_without_topic(q)
    scores = pipe.scorer.relation_scores(plain)
    print("Q:", q)
    print("topic:", topic, " gold:", gold[:5])
    print("plain:", plain)
    print("relation scores:")
    for r, s in sorted(scores.items(), key=lambda kv: -kv[1]):
        print("   %-18s %.4f" % (r, s))
    print("focus:", pipe.scorer.focus_relations(plain))
    print("rel words coverage debug:", pipe.scorer.relation_word_coverage(plain, ["starred_actors", "directed_by"]))

    searcher = pipe.skeleton_searcher
    print("\nmoves:", searcher.candidate_moves(scores))
    mcts = searcher.mcts(topic, scores, plain)
    print("\n--- MCTS top10 ---")
    for seq, sc in mcts[:10]:
        print("  %-70s %.4f" % (" ".join(("+" if s.direction > 0 else "-") + s.relation for s in seq), sc))

    ga = searcher.ga(topic, scores, plain, mcts)
    print("\n--- GA top10 ---")
    for seq, sc in ga[:10]:
        print("  %-70s %.4f" % (" ".join(("+" if s.direction > 0 else "-") + s.relation for s in seq), sc))

    pred = pipe.answer(q, top_k=5)
    print("\n--- prediction ---")
    print("top:", pred.answers[:5])
    print("hit:", pred.top1 in gold)


if __name__ == "__main__":
    main()

