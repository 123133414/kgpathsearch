# -*- coding: utf-8 -*-
"""知识图谱索引层。

数据结构刻意保持轻量：全部基于 Python 内置 dict / list，不依赖 numpy，
以便在无第三方库的环境中直接运行与部署。
"""

from __future__ import annotations

import os


class KnowledgeGraph:
    """有向多关系图，同时维护正向与反向邻接表。

    Attributes:
        out_edges: (subject, relation) -> [object, ...]
        in_edges:  (object, relation) -> [subject, ...]
        out_rels:  subject -> [relation, ...]  去重后的出边关系
        in_rels:   object  -> [relation, ...]  去重后的入边关系
        entities:  实体集合
        relations: 关系集合
    """

    def __init__(self) -> None:
        self.out_edges: dict[tuple[str, str], list[str]] = {}
        self.in_edges: dict[tuple[str, str], list[str]] = {}
        self.out_rels: dict[str, list[str]] = {}
        self.in_rels: dict[str, list[str]] = {}
        self.entities: set[str] = set()
        self.relations: set[str] = set()
        self.triple_count = 0

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        """从 ``subject|relation|object`` 格式的文本加载图。"""
        kg = cls()
        tmp_rel: dict[str, set[str]] = {}
        with open(path, encoding="utf-8") as fp:
            for line in fp:
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) != 3:
                    continue
                s, r, o = parts
                kg.out_edges.setdefault((s, r), []).append(o)
                kg.in_edges.setdefault((o, r), []).append(s)
                tmp_rel.setdefault(s, set()).add(r)
                kg.entities.add(s)
                kg.entities.add(o)
                kg.relations.add(r)
                kg.triple_count += 1
        kg.out_rels = {k: sorted(v) for k, v in tmp_rel.items()}
        # 反向关系需从 in_edges 重新统计键
        tmp_in: dict[str, set[str]] = {}
        for (o, r) in kg.in_edges:
            tmp_in.setdefault(o, set()).add(r)
        kg.in_rels = {k: sorted(v) for k, v in tmp_in.items()}
        return kg

    # ---------------- 基础查询 ----------------

    def neighbours(self, entity: str, relation: str, direction: int) -> list[str]:
        """沿 relation 取邻居。direction=+1 走正向，-1 走反向。"""
        key = (entity, relation)
        if direction > 0:
            return self.out_edges.get(key, ())
        return self.in_edges.get(key, ())

    def available_moves(self, entity: str) -> list[tuple[str, int]]:
        """返回该实体上所有可走的 (relation, direction)。"""
        moves = [(r, 1) for r in self.out_rels.get(entity, ())]
        moves.extend((r, -1) for r in self.in_rels.get(entity, ()))
        return moves

    def contains(self, entity: str) -> bool:
        return entity in self.entities


def load_qa(path: str) -> list[tuple[str, str, list[str]]]:
    """加载 MetaQA 风格的问答文件。

    Returns:
        [(question, topic_entity, [answers...]), ...]
    """
    items = []
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if not line:
                continue
            q, ans = line.split("\t")
            start = q.find("[")
            end = q.find("]")
            topic = q[start + 1:end]
            answers = [a for a in ans.split("|") if a]
            items.append((q, topic, answers))
    return items


def strip_marks(question: str) -> str:
    """去掉实体标注括号，保留题干文本供语义模块使用。"""
    return question.replace("[", "").replace("]", "")


def default_data_dir() -> str:
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "03_数据",
    )
