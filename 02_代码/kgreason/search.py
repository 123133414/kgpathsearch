# -*- coding: utf-8 -*-
"""实体层 A* 实例化与对比式答案聚合。

该模块负责把"关系骨架"落实到具体实体路径上，并把多条路径的证据汇成
答案排序。所有答案都必须由真实路径支撑，因此天然具备结构化反幻觉能力。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from .config import SearchConfig
from .kg import KnowledgeGraph


@dataclass(frozen=True)
class Step:
    """骨架中的一步：关系 + 方向。"""

    relation: str
    direction: int = 1

    def key(self) -> tuple[str, int]:
        return (self.relation, self.direction)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        arrow = "->" if self.direction > 0 else "<-"
        return "%s%s" % (arrow, self.relation)


@dataclass
class PathEvidence:
    """一条可解释的推理路径。"""

    nodes: list[str]
    steps: list[Step]
    semantic_scores: list[float]
    score: float

    def to_dict(self) -> dict:
        return {
            "nodes": self.nodes,
            "relations": [
                {"relation": s.relation, "direction": s.direction,
                 "semantic": round(sc, 4)}
                for s, sc in zip(self.steps, self.semantic_scores)
            ],
            "score": round(self.score, 4),
            "text": " ".join(
                "%s -[%s]- %s" % (self.nodes[i],
                                  ("" if s.direction > 0 else "^") + s.relation,
                                  self.nodes[i + 1])
                for i, s in enumerate(self.steps)
            ),
        }


@dataclass
class Instantiation:
    """一次骨架实例化的结果。"""

    skeleton: tuple[Step, ...]
    skeleton_score: float
    paths: list[PathEvidence] = field(default_factory=list)
    answers: dict[str, float] = field(default_factory=dict)
    reachable: int = 0


class PathSearcher:
    """在给定骨架上做启发式最优优先展开（A*）。"""

    def __init__(self, kg: KnowledgeGraph, cfg: SearchConfig):
        self.kg = kg
        self.cfg = cfg
        self._degree_cache: dict[str, int] = {}

    # ---------------- 工具 ----------------

    def _degree_fast(self, entity: str) -> int:
        """实体总度数（出边 + 入边），带缓存。"""
        if entity in self._degree_cache:
            return self._degree_cache[entity]
        total = 0
        for r in self.kg.out_rels.get(entity, ()):
            total += len(self.kg.out_edges.get((entity, r), ()))
        for r in self.kg.in_rels.get(entity, ()):
            total += len(self.kg.in_edges.get((entity, r), ()))
        self._degree_cache[entity] = total
        return total

    # ---------------- 核心：A* 展开 ----------------

    def instantiate(self, topic: str, skeleton: tuple[Step, ...],
                    semantic_scores: dict[str, float],
                    skeleton_score: float) -> Instantiation:
        """按骨架在实体层做 A* 展开，返回路径证据与答案分布。"""
        result = Instantiation(skeleton=skeleton, skeleton_score=skeleton_score)
        if not skeleton:
            return result

        step_scores = [semantic_scores.get(s.relation, 0.0) for s in skeleton]
        # 状态：(entity, depth, acc_sem, acc_spec, nodes)
        # A* 的 f = 已获收益 g + 剩余乐观估计 h；这里 g 取语义累计减去特异度惩罚
        h_rest = [0.0] * (len(skeleton) + 1)
        for i in range(len(skeleton) - 1, -1, -1):
            h_rest[i] = h_rest[i + 1] + step_scores[i]

        counter = 0
        heap = [(-(step_scores[0] + h_rest[0]), counter, topic, 0, 0.0, 0.0, [topic])]
        paths: list[PathEvidence] = []
        seen_states: set[tuple[str, int]] = set()

        while heap:
            _, _, entity, depth, acc_sem, acc_spec, nodes = heapq.heappop(heap)
            if depth == len(skeleton):
                paths.append(PathEvidence(
                    nodes=nodes,
                    steps=list(skeleton),
                    semantic_scores=step_scores,
                    score=acc_sem - acc_spec,
                ))
                if len(paths) >= self.cfg.max_paths:
                    break
                continue

            nxt_depth = depth + 1
            step = skeleton[depth]
            nbrs = self.kg.neighbours(entity, step.relation, step.direction)
            result.reachable += len(nbrs)
            expanded = 0
            for nb in nbrs:
                if not self.kg.contains(nb):
                    continue
                spec = 0.0
                if self.cfg.hub_penalty:
                    spec = math.log1p(self._degree_fast(nb)) * 0.05 * self.cfg.hub_penalty
                new_sem = acc_sem + step_scores[depth]
                new_spec = acc_spec + spec
                remaining = h_rest[nxt_depth] - h_rest[len(skeleton)]
                priority = new_sem - new_spec + remaining
                counter += 1
                heapq.heappush(heap, (-priority, counter, nb, nxt_depth,
                                      new_sem, new_spec, nodes + [nb]))
                expanded += 1
                if expanded >= self.cfg.a_star_beam:
                    break
            # beam 剪枝：堆中同深度状态过多时丢弃低分尾部
            if len(heap) > self.cfg.a_star_beam * 4:
                heap = heapq.nsmallest(self.cfg.a_star_beam * 2, heap)
                heapq.heapify(heap)

        result.paths = paths
        return result

    # ---------------- 对比式答案聚合 ----------------

    def aggregate(self, instantiations: list[Instantiation], question: str,
                  topic: str = "", expected_type: str = "entity",
                  cfg: SearchConfig | None = None) -> dict[str, float]:
        """把多个骨架的路径证据融合成答案得分。

        采用"对比式"聚合：同一答案若被多条路径、多个互不相同的骨架同时支持，
        则置信度提升；若只被低分骨架偶然覆盖，则被压制。这构成了检索增强的
        对比信号，用于抑制仅凭字面相似度产生的伪答案。

        结构约束：答案不能是主题实体本身，也不能是路径中的中间节点——
        这类"绕回自身"的结果在语义上不构成答案（例如 "X 写的电影的编剧"
        首选的往往是 X 自己）。
        """
        raw: dict[str, float] = {}
        support: dict[str, int] = {}
        best_evidence: dict[str, float] = {}
        skel_support: dict[str, set[int]] = {}

        for idx, inst in enumerate(instantiations):
            if not inst.paths:
                continue
            for p in inst.paths:
                ans = p.nodes[-1]
                if topic and (ans == topic or ans in p.nodes[:-1]):
                    continue  # 环状路径不产生有效答案
                # 每步平均语义：避免长路径仅凭"步数多"累积出虚高分
                per_step = p.score / max(1, len(p.steps))
                # 答案的"最佳证据" = 骨架置信度² × 路径每步语义。
                # 对骨架分做平方，使高置信骨架的裁决权快速拉开，
                # 避免低分骨架凭"路径条数多"淹没正确答案。
                evidence = (inst.skeleton_score ** 2) * per_step
                best_evidence[ans] = max(best_evidence.get(ans, -1e9), evidence)
                raw[ans] = raw.get(ans, 0.0) + 1.0
                support[ans] = support.get(ans, 0) + 1
                skel_support.setdefault(ans, set()).add(idx)

        scored: dict[str, float] = {}
        w = cfg or self.cfg
        for ans in raw:
            support_term = w.w_support * math.log1p(len(skel_support.get(ans, ())))
            hub = w.hub_penalty * math.log1p(self._degree_fast(ans))
            typed = w.w_type * type_bonus(ans, expected_type)
            scored[ans] = (
                w.w_semantic * best_evidence.get(ans, 0.0)
                + support_term
                + 0.08 * math.log1p(raw[ans])
                - hub
                + typed
            )
        return scored


def type_bonus(answer: str, expected_type: str) -> float:
    """答案类型一致性：数值型问题给数字答案加分，否则给实体答案加分。"""
    is_numeric = answer.replace(".", "", 1).isdigit()
    if expected_type == "numeric":
        return 1.0 if is_numeric else -0.6
    return -1.0 if is_numeric else 0.2
