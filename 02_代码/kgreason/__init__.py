# -*- coding: utf-8 -*-
"""kgreason: 面向知识图谱多跳推理的混合路径搜索框架。

模块划分：
    kg         知识图谱索引与数据加载
    semantic   语义引导（关系相关度 + 答案类型期望，支持 LLM 后端）
    search     实体层 A* 实例化与对比式答案聚合
    skeleton   骨架层 MCTS + 遗传算法搜索
    pipeline   端到端推理流水线
    calibrate  小样本特征校准（权重网格搜索）
"""

from .config import SearchConfig
from .kg import KnowledgeGraph, load_qa, strip_marks
from .pipeline import Prediction, ReasoningPipeline
from .search import PathEvidence, PathSearcher, Step
from .semantic import LexicalSemanticScorer, LLMSemanticScorer
from .skeleton import SkeletonSearcher

__all__ = [
    "SearchConfig",
    "KnowledgeGraph",
    "load_qa",
    "strip_marks",
    "ReasoningPipeline",
    "Prediction",
    "PathSearcher",
    "PathEvidence",
    "Step",
    "SkeletonSearcher",
    "LexicalSemanticScorer",
    "LLMSemanticScorer",
]

__version__ = "1.0.0"
