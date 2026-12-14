"""政策的关键词检索和排名融合，不依赖分词词典或单独的搜索服务。"""

import math
import re
from collections import Counter, defaultdict


def tokenize(text: str) -> list[str]:
    """中文取相邻双字，型号、故障码和状态名整词保留，如 P-01、in_progress。"""
    terms = []
    for word in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u3400-\u9fff]+", text.lower()):
        if word.isascii() or len(word) == 1:
            terms.append(word)
        else:
            terms.extend(word[i:i + 2] for i in range(len(word) - 1))
    return terms


def bm25(question: str, corpus: list[dict], top_k: int) -> list[dict]:
    """小型制度库直接在内存中打分。只保留有词命中的条款，不让零分条款参与 RRF。"""
    terms = set(tokenize(question))
    if not terms or not corpus:
        return []
    counts = [Counter(tokenize(c["text"])) for c in corpus]
    df = Counter(t for row in counts for t in terms.intersection(row))
    n = len(corpus)
    avg_length = sum(row.total() for row in counts) / n
    if not avg_length:
        return []
    k1, b = 1.5, 0.75
    weights = {
        t: math.log1p((n - freq + 0.5) / (freq + 0.5))
        for t, freq in sorted(df.items())
    }
    ranking = []
    for chunk, row in zip(corpus, counts):
        norm = k1 * (1 - b + b * row.total() / avg_length)
        score = sum(w * (k1 + 1) * row[t] / (row[t] + norm) for t, w in weights.items() if t in row)
        if score > 0:
            ranking.append({**chunk, "bm25_score": score})
    return sorted(ranking, key=lambda c: (-c["bm25_score"], c["chunk_id"]))[:top_k]


def fuse(dense: list[dict], lexical: list[dict], top_k: int) -> list[dict]:
    """RRF 按名次合并，避免直接叠加不同量纲的余弦距离与 BM25 分数。"""
    scores = defaultdict(float)
    chunks = {}
    for ranking in (dense, lexical):
        for rank, row in enumerate(ranking, start=1):
            key = row["chunk_id"]
            scores[key] += 1 / (60 + rank)
            chunks.setdefault(key, row)
    # 同分时保留向量候选优先的稳定顺序。
    return [
        {**chunks[key], "rrf_score": scores[key]}
        for key in sorted(scores, key=scores.get, reverse=True)[:top_k]
    ]
