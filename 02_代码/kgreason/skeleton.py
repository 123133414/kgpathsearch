# -*- coding: utf-8 -*-
"""骨架层搜索：蒙特卡洛树搜索（MCTS）+ 遗传算法（GA）。

设计动机
--------
多跳推理的组合爆炸发生在"实体 × 关系"两个维度上。本模块把搜索拆成两层：
先在**关系骨架空间**（9 种关系 × 2 个方向，长度 1~3）里搜索候选骨架，
再交给实体层做 A* 实例化。骨架空间规模只有千级，且可被语义引导强约束，
因此搜索效率与可解释性都显著优于直接在实体图上盲目扩展。

MCTS 负责"序贯构造"骨架（含提前终止，实现路径长度自适应）；
GA 负责在 MCTS 找到的高分区做组合精修（交叉/变异跳出局部最优）。

无监督适应度由四项构成：语义一致性、问句关系词覆盖率、答案特异性、
路径可达性，并减去长度惩罚。所有权重由小样本校准确定（见 calibrate.py）。
"""

from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass

from .config import SearchConfig
from .search import PathSearcher, Step
from .semantic import LexicalSemanticScorer


@dataclass
class SkeletonScore:
    """骨架的一次评估结果。"""

    fitness: float
    semantic: float
    coverage: float
    specificity: float
    lex_coverage: float
    focus_bonus: float
    answers: int
    paths: int


class SkeletonSearcher:
    """关系骨架搜索器。

    Args:
        searcher: 实体层搜索器，用于快速探测骨架可行性。
        cfg: 超参数。
        scorer: 语义打分器，用于覆盖率与焦点约束。
        seed: 随机种子，保证结果可复现。
    """

    def __init__(self, searcher: PathSearcher, cfg: SearchConfig,
                 scorer: LexicalSemanticScorer, seed: int = 42):
        self.searcher = searcher
        self.cfg = cfg
        self.scorer = scorer
        self.rng = random.Random(seed)
        self._cache: dict[tuple, SkeletonScore] = {}

    # ---------------- 候选动作 ----------------

    def candidate_moves(self, semantic_scores: dict[str, float], question: str = "") -> list[Step]:
        """按语义引导挑选候选 (关系, 方向) 动作。

        除语义阈值筛选外，强制加入"问句中出现的关系词"所映射的关系，
        保证搜索空间对问句的语义约束是完备的——否则像
        "... were in which languages" 这类低分词会被阈值误杀，
        导致正确答案的骨架根本无法被构造出来。
        """
        if self.cfg.use_semantic:
            ranked = sorted(semantic_scores.items(), key=lambda kv: -kv[1])
            cutoff = ranked[0][1] * 0.55 if ranked else 0.0
            relations = [r for r, s in ranked[: self.cfg.relation_topk] if s >= max(0.05, cutoff)]
            for r in self.scorer.required_relations(question):
                if r not in relations:
                    relations.append(r)
            if not relations:
                relations = [r for r, _ in ranked[:2]]
        else:
            relations = sorted(self.searcher.kg.relations)
        moves: list[Step] = []
        for r in relations:
            moves.append(Step(r, 1))
            moves.append(Step(r, -1))
        return moves

    # ---------------- 骨架评估（无监督可行度） ----------------

    def evaluate(self, topic: str, skeleton: tuple[Step, ...],
                 semantic_scores: dict[str, float], question: str) -> SkeletonScore:
        key = (topic, question, tuple(s.key() for s in skeleton))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if not skeleton:
            sc = SkeletonScore(-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
            self._cache[key] = sc
            return sc

        # 末跳逆反：最后一步恰是前一步的反向。它可能是合法的（"共同导演"：
        # 电影 -> 导演 -> 该导演的其他电影），也可能是退化往返。因此只给
        # 软惩罚，是否保留交由下面的"疑问焦点方向一致性"裁决。
        reverse_penalty = 0.0
        if len(skeleton) >= 2:
            last, prev = skeleton[-1], skeleton[-2]
            if last.relation == prev.relation and last.direction == -prev.direction:
                reverse_penalty = 0.45

        # 轻量探测：小 beam 快速实例化，避免为打分付出完整搜索代价
        cfg = SearchConfig(**{**self.cfg.__dict__, "a_star_beam": 14, "max_paths": 80})
        probe = PathSearcher(self.searcher.kg, cfg)
        inst = probe.instantiate(topic, skeleton, semantic_scores, 1.0)
        if not inst.paths:
            sc = SkeletonScore(-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
            self._cache[key] = sc
            return sc

        # 末跳权重加倍：答案"是什么"由最后一跳决定
        weights = [1.0] * (len(skeleton) - 1) + [2.0]
        step_scores = [semantic_scores.get(s.relation, 0.0) for s in skeleton]
        semantic = sum(w * s for w, s in zip(weights, step_scores)) / sum(weights)

        answers = {p.nodes[-1] for p in inst.paths}
        coverage = math.log1p(len(inst.paths)) / math.log1p(160)
        avg_deg = sum(probe._degree_fast(a) for a in answers) / max(1, len(answers))
        specificity = 1.0 / (1.0 + math.log1p(avg_deg))

        # 非相邻重复惩罚：形如 [-starred, +has_tags, +starred] 的骨架在语义上
        # 兜了一圈回到同类实体，等价于"问 A 却答回 A 的邻居"，结构冗余。
        # 注意相邻往返（+directed_by, -directed_by）是合法且必要的（"共同导演"），
        # 因此只惩罚不相邻的重复；而相邻且方向相同的完全重复则直接无效。
        redundant = 0
        seen_rels: list[str] = []
        for i, s in enumerate(skeleton):
            if s.relation in seen_rels[:-1]:
                redundant += 1
            seen_rels.append(s.relation)
        duplicated_step = 0.0
        for i in range(1, len(skeleton)):
            if skeleton[i].key() == skeleton[i - 1].key():
                duplicated_step = 0.6

        lex_cov, n_rel_words = self.scorer.relation_word_coverage(
            question, [s.relation for s in skeleton])
        # 疑问焦点方向一致性：末跳方向决定答案的"实体类别"。方向相符加分，
        # 方向相反扣分（问"谁导演"却沿 ^directed_by 走到电影，即为答非所问）。
        focus = self.scorer.focus_relations(question)
        focus_term = 0.0
        if focus:
            last = skeleton[-1].key()
            if last in focus:
                focus_term = 0.55
            elif (last[0], -last[1]) in focus:
                focus_term = -0.55
            else:
                # 问题已明确问"年份/语言/人物"，末跳却指向别的实体类别，属于
                # 典型的"答非所问"，需要显式扣分而不是中性处理。
                focus_term = -0.35

        length_penalty = 0.09 * (len(skeleton) - 1)
        # 长度先验：问句中出现几个关系词，路径通常就有几跳（"问导演"是多跳，
        # "问演员"是一跳）。这条先验专门压制"明明只问一件事却绕三跳"的骨架。
        expected_len = max(1, n_rel_words)
        length_match_penalty = 0.25 * abs(len(skeleton) - expected_len)
        # 语序先验：英文疑问句中心词在前、修饰短语在后，因此关系在路径中的
        # 出现顺序应与它在问句中的位置**相反**。逆序对被罚分。
        positions = [self.scorer.relation_position(question, s.relation) for s in skeleton]
        clean = [p if p < 10 ** 5 else None for p in positions]
        inversions = 0
        for i in range(len(clean)):
            for j in range(i + 1, len(clean)):
                if clean[i] is not None and clean[j] is not None and clean[i] < clean[j]:
                    inversions += 1
        order_penalty = 0.15 * inversions

        fitness = (
            self.cfg.w_semantic * semantic
            + self.cfg.w_coverage * coverage
            + self.cfg.w_specific * specificity
            + 1.00 * lex_cov
            + focus_term
            - length_penalty
            - length_match_penalty
            - order_penalty
            - 0.30 * redundant
            - reverse_penalty
            - duplicated_step
        )
        sc = SkeletonScore(fitness, semantic, coverage, specificity, lex_cov,
                           focus_term, len(answers), len(inst.paths))
        self._cache[key] = sc
        return sc

    # ---------------- MCTS ----------------

    def mcts(self, topic: str, semantic_scores: dict[str, float], question: str):
        """UCT 树搜索构造骨架，返回访问过的完整骨架及其适应度。"""
        moves = self.candidate_moves(semantic_scores, question)
        if not moves:
            return []
        max_hop = self.cfg.max_hop
        stats: dict[tuple, list[float]] = {(): [0, 0.0]}
        finished: dict[tuple, float] = {}

        def uct(prefix: tuple, move: Step) -> float:
            child = prefix + (move,)
            n_child, v_child = stats.get(child, [0, 0.0])
            n_parent = stats[prefix][0]
            q = v_child / n_child if n_child else 0.4
            bonus = self.cfg.mcts_c * math.sqrt(math.log(n_parent + 1) / (n_child + 1))
            prior = semantic_scores.get(move.relation, 0.0) * 0.4
            return q + bonus + prior

        def rollout(prefix: tuple) -> tuple[float, tuple]:
            seq = prefix
            while len(seq) < max_hop:
                if seq and self.rng.random() < 0.25:  # 提前终止：长度自适应
                    break
                pool = [m for m in moves if not (seq and m.key() == seq[-1].key())]
                if not pool:
                    break
                pool.sort(key=lambda m: -semantic_scores.get(m.relation, 0.0))
                top = pool[: max(2, len(pool) // 3)]
                seq = seq + (self.rng.choice(top),)
            return self.evaluate(topic, seq, semantic_scores, question).fitness, seq

        for _ in range(self.cfg.mcts_iterations):
            prefix: tuple = ()
            path = [prefix]
            while len(prefix) < max_hop:
                legal = [m for m in moves if not (prefix and m.key() == prefix[-1].key())]
                if not legal:
                    break
                legal.sort(key=lambda m: -uct(prefix, m))
                child = prefix + (legal[0],)
                if child not in stats:
                    stats[child] = [0, 0.0]
                    prefix = child
                    path.append(prefix)
                    break
                stats[child][0] += 1
                prefix = child
                path.append(prefix)
            value, seq = rollout(prefix)
            finished[seq] = max(finished.get(seq, -9.0), value)
            for node in path:
                stats.setdefault(node, [0, 0.0])
                stats[node][0] += 1
                stats[node][1] += value
                # 中间前缀同样作为候选骨架参与评估：路径长度由数据决定，
                # 不能只把 rollout 终点当作候选，否则 1~2 跳骨架将永远缺席。
                if node:
                    node_value = self.evaluate(topic, node, semantic_scores, question).fitness
                    finished[node] = max(finished.get(node, -9.0), node_value)

        return sorted(finished.items(), key=lambda kv: -kv[1])

    # ---------------- GA ----------------

    def ga(self, topic: str, semantic_scores: dict[str, float], question: str,
           seeds: list[tuple[tuple, float]]):
        """在 MCTS 结果上做遗传算法精修。"""
        moves = self.candidate_moves(semantic_scores, question)
        if not moves:
            return []
        max_hop = self.cfg.max_hop
        rel_sorted = sorted(moves, key=lambda m: -semantic_scores.get(m.relation, 0.0))

        def random_skeleton() -> tuple:
            length = self.rng.randint(1, max_hop)
            seq: tuple = ()
            for _ in range(length):
                pool = [m for m in rel_sorted if not (seq and m.key() == seq[-1].key())]
                if not pool:
                    break
                seq = seq + (self.rng.choice(pool[: max(2, len(pool) // 2)]),)
            return seq

        population: list[tuple] = [s for s, _ in seeds[: max(2, self.cfg.ga_population // 2)]]
        seen = set(population)
        guard = 0
        while len(population) < self.cfg.ga_population and guard < self.cfg.ga_population * 20:
            guard += 1
            cand = random_skeleton()
            if cand and cand not in seen:
                seen.add(cand)
                population.append(cand)
        if not population:
            return []

        def fit(seq: tuple) -> float:
            return self.evaluate(topic, seq, semantic_scores, question).fitness

        fitness_map = {seq: fit(seq) for seq in population}

        def tournament() -> tuple:
            k = min(3, len(population))
            cands = self.rng.sample(population, k=k)
            return max(cands, key=lambda s: fitness_map.get(s, -9.0))

        best: dict[tuple, float] = dict(fitness_map)
        for _ in range(self.cfg.ga_generations):
            ranked = sorted(population, key=lambda s: -fitness_map.get(s, -9.0))
            offspring = ranked[: self.cfg.ga_elite]
            while len(offspring) < self.cfg.ga_population:
                p1 = tournament()
                child = p1
                if self.rng.random() < self.cfg.ga_crossover:
                    p2 = tournament()
                    if p1 and p2:
                        cut = self.rng.randint(1, min(len(p1), len(p2)))
                        child = p1[:cut] + p2[cut:]
                if self.rng.random() < self.cfg.ga_mutation and child:
                    idx = self.rng.randrange(len(child))
                    pool = [m for m in moves if m.key() != child[idx].key()]
                    if pool:
                        child = child[:idx] + (self.rng.choice(pool),) + child[idx + 1:]
                child = child[:max_hop]
                if child:
                    offspring.append(child)
            # 补齐并重估适应度
            if len(offspring) < self.cfg.ga_population:
                offspring.append(random_skeleton())
            population = [s for s in offspring if s][: self.cfg.ga_population]
            for seq in population:
                if seq not in fitness_map:
                    fitness_map[seq] = fit(seq)
                best[seq] = max(best.get(seq, -9.0), fitness_map[seq])

        return sorted(best.items(), key=lambda kv: -kv[1])

    # ---------------- 对外接口 ----------------

    def search(self, topic: str, semantic_scores: dict[str, float],
               question: str, top_b: int = 3):
        """返回 top_b 个骨架及得分（MCTS → GA 串行）。"""
        if not self.searcher.kg.contains(topic):
            return []
        # 随机数种子由问题文本派生，保证同一问题的多次调用结果完全一致（可复现）
        self.rng.seed(zlib.crc32((question or "").encode("utf-8")))

        mcts_ranked = self.mcts(topic, semantic_scores, question) if self.cfg.use_mcts else []
        if self.cfg.use_ga:
            pool = self.ga(topic, semantic_scores, question, mcts_ranked)
        else:
            pool = mcts_ranked

        if not pool:
            # 兜底：单步语义最优
            best_rel = max(semantic_scores.items(), key=lambda kv: kv[1])[0]
            pool = [((Step(best_rel, 1),), 0.5)]

        seen: set[tuple] = set()
        result = []
        for seq, score in pool:
            if not seq:
                continue
            key = tuple(s.key() for s in seq)
            if key in seen:
                continue
            seen.add(key)
            result.append((seq, score))
            if len(result) >= top_b:
                break

        # 自锁兜底：语义筛得太严时（例如问句用 "described with" 而图谱里只有
        # directed_by），所有候选骨架都走不通。此时放开语义剪枝，改为枚举主题
        # 实体上真实存在的边，保证系统不会因词典覆盖不足而整体拒答。
        if not result or result[0][1] <= -4.0:
            fallback = self._fallback(topic, semantic_scores, question)
            if fallback:
                result = fallback
        return result

    def _fallback(self, topic: str, semantic_scores: dict[str, float], question: str):
        """枚举主题实体上真实存在的单步边作为最后手段。"""
        candidates = []
        for r, d in self.searcher.kg.available_moves(topic):
            seq = (Step(r, d),)
            score = self.evaluate(topic, seq, semantic_scores, question).fitness
            if score > -4.0:
                candidates.append((seq, score))
        candidates.sort(key=lambda kv: -kv[1])
        return candidates[:3]

