# -*- coding: utf-8 -*-
"""端到端推理流水线：语义解析 → 骨架搜索 → 实体实例化 → 对比聚合。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import SearchConfig
from .kg import KnowledgeGraph, strip_marks
from .search import PathEvidence, PathSearcher, Step
from .semantic import LexicalSemanticScorer, SemanticScorer
from .skeleton import SkeletonSearcher


@dataclass
class Prepared:
    """与排序权重无关的中间结果，供校准与推理复用。"""

    question: str
    topic: str
    plain: str
    candidates: list = field(default_factory=list)
    instantiations: list = field(default_factory=list)
    semantic_scores: dict = field(default_factory=dict)
    expected_type: str = "entity"
    blocked: bool = False
    note: str = ""


@dataclass
class Prediction:
    """一次推理的完整输出，可直接序列化为前端 JSON。"""

    question: str
    topic: str
    answers: list[tuple[str, float]] = field(default_factory=list)
    paths: list[PathEvidence] = field(default_factory=list)
    skeletons: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    blocked: bool = False
    note: str = ""

    @property
    def top1(self) -> str | None:
        return self.answers[0][0] if self.answers else None

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "topic": self.topic,
            "answers": [{"entity": a, "score": round(s, 4)} for a, s in self.answers],
            "paths": [p.to_dict() for p in self.paths],
            "skeletons": self.skeletons,
            "latency_ms": round(self.latency_ms, 2),
            "blocked": self.blocked,
            "note": self.note,
        }


class ReasoningPipeline:
    """混合路径搜索推理系统。

    Args:
        kg: 已加载的知识图谱。
        cfg: 搜索超参数。
        scorer: 语义打分器；缺省使用离线词面打分器。
    """

    def __init__(self, kg: KnowledgeGraph, cfg: SearchConfig | None = None,
                 scorer: SemanticScorer | None = None):
        self.kg = kg
        self.cfg = cfg or SearchConfig()
        self.scorer = scorer or LexicalSemanticScorer(kg.relations)
        self.searcher = PathSearcher(kg, self.cfg)
        self.skeleton_searcher = SkeletonSearcher(self.searcher, self.cfg, self.scorer)

    def prepare(self, question: str, top_b: int = 3) -> Prepared:
        """执行与排序权重无关的全部计算（语义解析、骨架搜索、路径实例化）。

        把这段结果缓存下来后，切换排序权重只需重跑 aggregate，
        这是小样本特征校准能在分钟级完成网格搜索的前提。
        """
        topic = extract_topic(question)
        plain = question_without_topic(question)
        prep = Prepared(question=question, topic=topic, plain=plain)

        if not self.kg.contains(topic):
            prep.blocked = True
            prep.note = "主题实体不在知识图谱中，拒答以避免无依据生成"
            return prep

        semantic_scores = self.scorer.relation_scores(plain)
        if not self.cfg.use_semantic:
            # 消融：退化为均匀先验，等价于无语义引导的盲目搜索
            semantic_scores = {r: 0.5 for r in self.kg.relations}

        candidates = self.skeleton_searcher.search(topic, semantic_scores, plain, top_b=top_b)
        if not candidates:
            prep.blocked = True
            prep.note = "在预算内未找到可走通的推理路径，拒绝给出无证据答案"
            return prep

        prep.candidates = candidates
        prep.semantic_scores = semantic_scores
        for seq, sk_score in candidates:
            prep.instantiations.append(
                self.searcher.instantiate(topic, seq, semantic_scores, sk_score))
        prep.expected_type = self.scorer.answer_type(plain)
        return prep

    def rank(self, prep: Prepared, top_k: int = 5,
             cfg: SearchConfig | None = None) -> list[tuple[str, float]]:
        scored = self.searcher.aggregate(prep.instantiations, prep.plain, prep.topic,
                                         prep.expected_type, cfg)
        return sorted(scored.items(), key=lambda kv: -kv[1])[:top_k]

    def answer(self, question: str, top_k: int = 5, top_b: int = 3) -> Prediction:
        t0 = time.perf_counter()
        prep = self.prepare(question, top_b=top_b)
        pred = Prediction(question=question, topic=prep.topic,
                          blocked=prep.blocked, note=prep.note)
        if prep.blocked:
            pred.latency_ms = (time.perf_counter() - t0) * 1000
            return pred

        pred.answers = self.rank(prep, top_k=top_k)

        # 汇总可解释路径：只展示能够支撑最终答案的证据链，
        # 避免把未进入答案榜的路径当作"答案"呈现给用户。
        answer_set = {a for a, _ in pred.answers}
        paths: list[PathEvidence] = []
        for inst in prep.instantiations:
            paths.extend(p for p in inst.paths if p.nodes[-1] in answer_set)
        if not paths:  # 极端情况：答案来自聚合而非单条路径
            for inst in prep.instantiations:
                paths.extend(inst.paths)
        paths.sort(key=lambda p: -p.score)
        seen: set[tuple] = set()
        for p in paths:
            key = (p.nodes[-1], tuple(p.nodes[:-1]))
            if key in seen:
                continue
            seen.add(key)
            pred.paths.append(p)
            if len(pred.paths) >= 8:
                break

        pred.skeletons = [
            {
                "skeleton": [{"relation": s.relation, "direction": s.direction} for s in seq],
                "text": " ".join(("+" if s.direction > 0 else "-") + s.relation for s in seq),
                "score": round(float(sk), 4),
            }
            for seq, sk in prep.candidates
        ]
        pred.latency_ms = (time.perf_counter() - t0) * 1000
        return pred


def extract_topic(question: str) -> str:
    """从问题中抽取主题实体（MetaQA 用 [实体] 标注）。"""
    if "[" in question and "]" in question:
        return question[question.find("[") + 1: question.find("]")]
    return question.strip()


def question_without_topic(question: str) -> str:
    """去掉实体标注片段，避免实体名中的词污染关系语义打分。

    例如问题 "who starred in [Written on the Wind]" 中，"Written" 会被误判成
    关系 written_by 的证据，剔除实体后语义引导只依据真正的疑问描述。
    """
    import re

    plain = re.sub(r"\[[^\]]*\]", " ", question)
    return re.sub(r"\s+", " ", plain).strip()
