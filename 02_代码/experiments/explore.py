# -*- coding: utf-8 -*-
"""数据探查：知识库规模、关系分布、问题模板分布。"""
import collections
import os
import sys

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "03_数据")


def main():
    rel = collections.Counter()
    subj = set()
    obj = set()
    n = 0
    with open(os.path.join(DATA, "kb.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            s, r, o = line.split("|")
            n += 1
            rel[r] += 1
            subj.add(s)
            obj.add(o)
    print("triples=%d  subjects=%d  objects=%d  relations=%d" % (n, len(subj), len(obj), len(rel)))
    print("entities(union)=%d" % len(subj | obj))
    print("--- relation distribution ---")
    for r, c in rel.most_common():
        print("%-20s %8d  avg_tail=%.2f" % (r, c, c / max(1, len(subj))))

    for hop in ("1", "2", "3"):
        p = os.path.join(DATA, "%shop_qa_test.txt" % hop)
        with open(p, encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f if l.strip()]
        nans = sum(len(l.split("\t")[1].split("|")) for l in lines)
        print("%s-hop: q=%d  avg_answers=%.2f" % (hop, len(lines), nans / len(lines)))
        tmpl = collections.Counter()
        for l in lines:
            q = l.split("\t")[0]
            # 去掉主题实体后按前 3 个词做粗模板
            head = q.split("[")[0].strip()
            tmpl[" ".join(head.split()[:4])] += 1
        for t, c in tmpl.most_common(8):
            print("    %-48s %d" % (t, c))


if __name__ == "__main__":
    main()
