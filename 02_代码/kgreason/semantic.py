# -*- coding: utf-8 -*-
"""语义引导模块。

作用是把自然语言问题映射为"关系骨架上的偏好分布"，为上层搜索提供：
  1. 关系级语义相关度 ``relation_scores``；
  2. 关系在问句中的出现次序（用于约束骨架顺序）；
  3. 答案类型期望（数值型 / 实体型），用于结果校验。

实现说明：
本模块的语义打分器是**可插拔**的。默认实现 ``LexicalSemanticScorer`` 只用字符
n-gram 余弦相似度 + 领域同义词典 + 语料 IDF，完全离线、零依赖、可复现；
``LLMSemanticScorer`` 预留标准 HTTP 接口，可无缝替换为大模型语义判断，
因此论文中报告的实验结果是"以词面语义打分器代理大模型引导"的下界表现。
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "and",
    "or", "is", "are", "was", "were", "be", "been", "do", "does", "did", "that",
    "this", "these", "those", "what", "which", "who", "whom", "whose", "when",
    "where", "how", "all", "any", "some", "there", "their", "they", "it", "its",
    "as", "from", "into", "share", "shared", "same", "also",
}

# 领域同义词典：把问句中的常见说法映射到知识图谱的关系名上。
# 该词典只描述"词形/近义"关系，不包含任何具体问题的答案信息。
RELATION_LEXICON = {
    "directed_by": ["direct", "directed", "director", "directors", "directing", "helm",
                    "directs", "filmmaker"],
    "written_by": ["write", "written", "writer", "writers", "wrote", "writes",
                   "screenplay", "script", "scripted", "co-wrote", "cowrote",
                   "screenwriter", "screenwriters", "novelist", "author", "authors",
                   "penned", "pen"],
    "starred_actors": ["star", "starred", "starring", "stars", "actor", "actors",
                       "actress", "actresses", "cast", "act", "acted", "acting",
                       "played", "play", "plays", "appear", "appears", "appeared",
                       "appearance", "performed"],
    "release_year": ["release", "released", "releases", "year", "years", "when",
                     "premiere", "premiered", "dated", "date", "dates"],
    "in_language": ["language", "languages", "spoken", "tongue"],
    "has_genre": ["genre", "genres", "type", "types", "kind", "kinds", "sort",
                  "sorts", "category", "categories", "style"],
    "has_tags": ["tag", "tags", "tagged", "keyword", "keywords", "theme", "themes",
                 "about", "topic", "topics", "describe", "described", "described",
                 "words", "word", "deal", "deals"],
    "has_imdb_rating": ["rating", "ratings", "rated", "rate", "score", "imdb"],
    "has_imdb_votes": ["vote", "votes", "voted", "voters", "voting", "popularity"],
}

NUMERIC_RELATIONS = {"release_year", "has_imdb_rating", "has_imdb_votes"}

# 疑问焦点 → 期望的末跳 (关系, 方向) 集合。末跳决定"答案是什么"，因此该约束
# 只作用于骨架最后一步。方向很关键：从电影出发 -directed_by- 得到导演（人），
# 从导演出发 -directed_by→ 得到电影，两者答案类型完全不同。
_PERSON = {("starred_actors", 1), ("directed_by", 1), ("written_by", 1)}
_MOVIE = {("starred_actors", -1), ("directed_by", -1), ("written_by", -1)}
FOCUS_RELATIONS = {
    "who": _PERSON,
    "person": _PERSON,
    "people": _PERSON,
    "actor": _PERSON,
    "actors": _PERSON,
    "director": _PERSON,
    "directors": _PERSON,
    "movie": _MOVIE,
    "movies": _MOVIE,
    "film": _MOVIE,
    "films": _MOVIE,
    "when": {("release_year", 1)},
    "year": {("release_year", 1)},
    "language": {("in_language", 1)},
    "languages": {("in_language", 1)},
    "genre": {("has_genre", 1)},
    "genres": {("has_genre", 1)},
    "type": {("has_genre", 1)},
    "types": {("has_genre", 1)},
    "kind": {("has_genre", 1)},
    "kinds": {("has_genre", 1)},
    "rating": {("has_imdb_rating", 1)},
    "ratings": {("has_imdb_rating", 1)},
    "vote": {("has_imdb_votes", 1)},
    "votes": {("has_imdb_votes", 1)},
    "tag": {("has_tags", 1)},
    "tags": {("has_tags", 1)},
}


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """小写分词并去掉停用词。"""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    return [t for t in tokens if t not in STOPWORDS]


def char_ngrams(text: str, n: int = 3) -> Counter:
    """字符 n-gram 词袋，对词形变化更稳健（directed / director 共享前缀片段）。"""
    text = " " + text.lower().replace("_", " ") + " "
    grams: Counter = Counter()
    for token in text.split():
        padded = "#" + token + "#"
        for i in range(len(padded) - n + 1):
            grams[padded[i:i + n]] += 1
    return grams


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    if not common:
        return 0.0
    num = sum(a[g] * b[g] for g in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return num / (na * nb) if na and nb else 0.0


class SemanticScorer:
    """语义打分基类。"""

    def relation_scores(self, question: str) -> dict[str, float]:
        raise NotImplementedError

    def answer_type(self, question: str) -> str:
        """返回期望答案类型：'numeric' 或 'entity'。"""
        q = question.lower()
        if "what year" in q or "when " in q or "release" in q or "rating" in q or "votes" in q:
            return "numeric"
        return "entity"

    def relation_word_coverage(self, question: str, skeleton_relations) -> tuple[float, int]:
        """问句中关系词被骨架覆盖的比例（软约束，用于抑制"答非所问"骨架）。"""
        return 1.0, 0

    def required_relations(self, question: str) -> set[str]:
        """问句中出现的关系词所对应的全部候选关系（用于保证搜索空间完备）。"""
        return set()

    def focus_relations(self, question: str) -> set[tuple[str, int]]:
        """疑问焦点对应的期望末跳 (关系, 方向) 集合。"""
        return set()


class LexicalSemanticScorer(SemanticScorer):
    """离线词面语义打分器：字符 n-gram 余弦 + 同义词典 + 语料 IDF 加权。

    Args:
        relations: 知识图谱中的关系名集合。
        idf: 可选的词项 IDF 表；为 None 时退化为等权。
    """

    def __init__(self, relations, idf: dict[str, float] | None = None, prior: dict[str, float] | None = None):
        self.relations = sorted(relations)
        self.idf = idf or {}
        self.prior = prior or {}
        self._rel_grams = {}
        self._rel_lex = {}
        for r in self.relations:
            words = [r.replace("_", " ")] + RELATION_LEXICON.get(r, [])
            self._rel_grams[r] = [char_ngrams(w) for w in words]
            self._rel_lex[r] = set(RELATION_LEXICON.get(r, [])) | {r.replace("_", " ")}
        self._question_scale = 1.0
        # 反向索引：词 -> 可能对应的关系集合，用于计算"问句关系词覆盖率"
        self.token_to_rels: dict[str, set[str]] = {}
        for r in self.relations:
            for lex in self._rel_lex[r]:
                for tok in lex.split():
                    self.token_to_rels.setdefault(tok, set()).add(r)

    # ---------------- 训练期：估计 IDF ----------------

    def fit(self, questions) -> "LexicalSemanticScorer":
        df: Counter = Counter()
        n = 0
        for q in questions:
            n += 1
            df.update(set(tokenize(q)))
        self.idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
        self._question_scale = 1.0
        return self

    # ---------------- 推理期 ----------------

    def relation_scores(self, question: str) -> dict[str, float]:
        plain = question.replace("[", " ").replace("]", " ")
        tokens = tokenize(plain)
        q_grams = char_ngrams(plain)
        q_tokens = set(tokens)
        weights = {t: self.idf.get(t, 1.0) for t in q_tokens}

        scores = {}
        for r in self.relations:
            sim = max(cosine(q_grams, g) for g in self._rel_grams[r])
            # 词形直接命中的加成（同义词表）
            hit = 1.0 if (self._rel_lex[r] & q_tokens) else 0.0
            # 部分匹配：关系词的前 5 个字符出现在问句词中
            partial = 0.0
            for lex in self._rel_lex[r]:
                if len(lex) >= 5 and any(lex[:5] in t for t in q_tokens):
                    partial = max(partial, 0.5)
            idf_bonus = 0.0
            if hit:
                idf_bonus = sum(weights.get(t, 1.0) for t in (self._rel_lex[r] & q_tokens)) / (len(q_tokens) or 1)
            score = 0.55 * sim + 0.30 * hit + 0.10 * partial + 0.05 * idf_bonus
            score += self.prior.get(r, 0.0)
            scores[r] = score
        return scores

    def ranked_relations(self, question: str, top_k: int | None = None):
        scores = self.relation_scores(question)
        order = sorted(scores.items(), key=lambda kv: -kv[1])
        return order[:top_k] if top_k else order

    def relation_position(self, question: str, relation: str) -> int:
        """关系对应词在问句中最早出现的位置（用于骨架顺序先验）。"""
        plain = question.lower().replace("_", " ")
        best = 10 ** 6
        for lex in self._rel_lex.get(relation, ()):
            idx = plain.find(lex)
            if 0 <= idx < best:
                best = idx
        return best

    def relation_word_coverage(self, question: str, skeleton_relations) -> tuple[float, int]:
        """问句中的关系词有多少被骨架覆盖。

        这是一条"语义完整性"软约束：问题里出现了 directed / starred / language
        这样的关系词，而骨架里没有对应关系，说明该骨架答非所问。
        """
        tokens = set(tokenize(question))
        rel_words = [t for t in tokens if t in self.token_to_rels]
        if not rel_words:
            return 1.0, 0
        rel_set = set(skeleton_relations)
        covered = sum(1 for t in rel_words if self.token_to_rels[t] & rel_set)
        return covered / len(rel_words), len(rel_words)

    def focus_relations(self, question: str) -> set[tuple[str, int]]:
        """判定疑问焦点，返回期望的末跳 (关系, 方向) 集合。

        自然语言里答案类型由**疑问词之后的核心名词**决定，而不是句中出现的
        所有名词。例如 "who acted in the films written by X" 的答案是演员，
        不是电影；而 "the films that share actors with X were in which
        languages" 是后置疑问句，焦点在最后一个 which 之后。
        因此这里取最后一个疑问词，并从它向后找第一个焦点名词。
        """
        qs = question.lower()
        marks = list(re.finditer(r"\b(which|what|who|whose|whom|when|where)\b", qs))
        if not marks:
            return set()
        pos, word = marks[-1].start(), marks[-1].group(1)
        if word in ("who", "whom", "whose"):
            return set(_PERSON)
        tail = qs[pos:]
        best: tuple[int, set] | None = None
        for w, rs in FOCUS_RELATIONS.items():
            m = re.search(r"\b" + w + r"s?\b", tail)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), rs)
        return set(best[1]) if best else set()

    def required_relations(self, question: str) -> set[str]:
        """列出问句中出现的所有关系词能映射到的关系。"""
        tokens = set(tokenize(question))
        rels: set[str] = set()
        for t in tokens:
            rels |= self.token_to_rels.get(t, set())
        return rels


class LLMSemanticScorer(SemanticScorer):
    """大模型语义引导后端（预留接口）。

    通过 OpenAI 兼容的 /v1/chat/completions 接口获取"问句—关系"相关度。
    为保证工程可用性，网络失败时自动回退到词面打分器，避免整条流水线崩溃。
    """

    PROMPT = (
        "你是知识图谱关系判别器。给定一个问题与若干关系名，"
        "请输出每个关系与问题语义的相关度（0-1 之间的小数）。"
        "只输出 JSON，形如 {\"关系名\": 0.0}，不要解释。"
    )

    def __init__(self, relations, endpoint: str, api_key: str, model: str,
                 fallback: LexicalSemanticScorer):
        self.relations = sorted(relations)
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.fallback = fallback
        self.cache: dict[str, dict[str, float]] = {}

    def relation_scores(self, question: str) -> dict[str, float]:
        if question in self.cache:
            return self.cache[question]
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": self.PROMPT},
                {"role": "user", "content": "问题：%s\n关系名：%s" % (
                    question, ", ".join(self.relations))},
            ],
        }
        try:
            req = urllib.request.Request(
                self.endpoint + "/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + self.api_key},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"]
            start, end = text.find("{"), text.rfind("}")
            raw = json.loads(text[start:end + 1])
            scores = {r: float(raw.get(r, 0.0)) for r in self.relations}
        except Exception:
            scores = self.fallback.relation_scores(question)
        self.cache[question] = scores
        return scores

    def ranked_relations(self, question: str, top_k: int | None = None):
        order = sorted(self.relation_scores(question).items(), key=lambda kv: -kv[1])
        return order[:top_k] if top_k else order

    def relation_position(self, question: str, relation: str) -> int:
        return self.fallback.relation_position(question, relation)

    def relation_word_coverage(self, question: str, skeleton_relations) -> tuple[float, int]:
        return self.fallback.relation_word_coverage(question, skeleton_relations)

    def focus_relations(self, question: str) -> set[tuple[str, int]]:
        return self.fallback.focus_relations(question)
