# -*- coding: utf-8 -*-
"""全局可调参数与打分权重。

所有权重集中在此，便于实验脚本做网格搜索与消融，也便于读者复现。
"""

from __future__ import annotations

import dataclasses
import math


@dataclasses.dataclass
class SearchConfig:
    """混合路径搜索的超参数。"""

    # 骨架搜索
    max_hop: int = 3                 # 允许的最长路径
    relation_topk: int = 5           # 语义引导保留的关系数（每方向）
    mcts_iterations: int = 96        # MCTS 迭代预算
    mcts_c: float = 1.2              # UCT 探索系数
    ga_population: int = 20          # 遗传算法种群规模
    ga_generations: int = 8          # 遗传算法迭代代数
    ga_elite: int = 4                # 精英保留数
    ga_mutation: float = 0.3         # 变异概率
    ga_crossover: float = 0.7        # 交叉概率

    # 实体层 A* 展开
    a_star_beam: int = 220           # 每层保留状态数
    max_paths: int = 600             # 单次实例化路径上限
    hub_penalty: float = 0.12        # 度数惩罚系数（抑制 hub 实体）

    # 适应度 / 排序权重（由小样本校准确定，见 experiments/calibrate.py）
    w_semantic: float = 1.4          # 语义一致性
    w_coverage: float = 0.5          # 路径可达性
    w_specific: float = 0.4          # 答案特异性
    w_skeleton: float = 0.6          # 骨架得分对答案排序的贡献
    w_support: float = 0.10          # 多路径/多骨架支持度
    w_type: float = 0.60             # 答案类型一致性

    # 消融开关
    use_semantic: bool = True        # 语义引导
    use_ga: bool = True              # 遗传算法优化
    use_mcts: bool = True            # MCTS 骨架搜索
    use_calibration: bool = True     # 小样本特征校准

    def describe(self) -> dict:
        return {k: v for k, v in dataclasses.asdict(self).items()}


def degree_penalty(degree: int, weight: float) -> float:
    """度数惩罚：越"大众"的实体越可能是枢纽噪声。"""
    return weight * math.log1p(degree)
