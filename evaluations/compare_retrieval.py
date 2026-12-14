"""共用候选和打分，比较不同检索策略。只读取本地模型，不调用回答 API。"""

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter

from evaluations.evaluate_policy_qa_extended import evidence_keys, evidence_refs, load_cases, write_json
from service_desk.paths import POLICY_DOCS_DIR, POLICY_INDEX_DIR, PROJECT_ROOT
from service_desk.rag.hybrid import bm25, fuse
from service_desk.rag.policy_documents import corpus_digest, load_policy_chunks

DATA = PROJECT_ROOT / "tests" / "data"
SETS = {"dev": "policy_dev", "test": "policy_test", "regression": "policy_qa_regression"}
DEPTH = 8
CUTOFFS = (2, 3)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_cases(split, corpus):
    cases = load_cases(DATA / f"{SETS[split]}.json", evidence_keys(evidence_refs(corpus)))
    if any(row.get("split", "regression") != split for row in cases):
        raise ValueError("题目与目标数据集不匹配")
    return cases


def metrics(rows, name, k):
    """完全命中要求取回全部标注条款。资料不足题无金标准证据，不计入检索分母。"""
    fractions, reciprocal = [], []
    multi = multi_hits = cross = cross_hits = 0
    for row in rows:
        required = set(row["required"])
        if not required:
            continue
        selected = row[name][:k]
        complete = required.issubset(selected)
        fractions.append(len(required.intersection(selected)) / len(required))
        reciprocal.append(next((1 / i for i, c in enumerate(selected, 1) if c in required), 0))
        if len(required) > 1:
            multi += 1
            multi_hits += int(complete)
        if len({key.split("::")[0] for key in required}) > 1:
            cross += 1
            cross_hits += int(complete)
    return {
        "n": len(fractions), "complete": fractions.count(1),
        "recall": round(statistics.mean(fractions), 4), "mrr": round(statistics.mean(reciprocal), 4),
        "multi_n": multi, "multi_complete": multi_hits, "cross_n": cross, "cross_complete": cross_hits,
    }


def strategies(question, corpus, index):
    from service_desk.rag.policy_reranking import rerank_policy_chunks
    from service_desk.rag.policy_retrieval import retrieve_policy_chunks

    dense = retrieve_policy_chunks(question, index, top_k=DEPTH)
    lexical = bm25(question, corpus, DEPTH)
    hybrid = fuse(dense, lexical, DEPTH)
    # 同一个问题-条款对只跑一次 CrossEncoder，每个方案仍只在自己的候选内排序。
    union = {c["chunk_id"]: c for c in dense + hybrid}
    scored = rerank_policy_chunks(question, list(union.values()), top_n=len(union))
    scores = {c["chunk_id"]: c["rerank_score"] for c in scored}

    def rank(pool):
        return sorted(pool, key=lambda c: -scores[c["chunk_id"]])

    pools = {"dense": dense, "bm25": lexical, "rrf": hybrid,
             "legacy": rank(dense[:3]), "dense_ce": rank(dense), "rrf_ce": rank(hybrid)}
    return {name: [c["chunk_id"] for c in pool] for name, pool in pools.items()}


def benchmark(split, index, output):
    from service_desk.rag.policy_retrieval import open_collection, indexed_chunks

    corpus = load_policy_chunks(str(POLICY_DOCS_DIR))
    digest = corpus_digest(corpus)
    if corpus_digest(indexed_chunks(open_collection(index))) != digest:
        raise ValueError("Chroma 与 docs 不一致，请先运行 python -m service_desk.rag.policy_index")
    cases = read_cases(split, corpus)
    rows = []
    for i, case in enumerate(cases, start=1):
        start = perf_counter()
        pools = strategies(case["question"], corpus, index)
        keys = [f"{f}::{s}" for f, s in sorted(evidence_keys(case["expected_evidence"]))]
        rows.append({"id": case["id"], "required": keys, **pools,
                     "experiment_ms": round((perf_counter() - start) * 1000, 1)})
        if i % 10 == 0:
            print(split, i, "/", len(cases), flush=True)
    stats = {f"{name}@{k}": metrics(rows, name, k) for name in pools for k in CUTOFFS}
    report = {
        "split": split, "corpus_sha256": digest, "cases_sha256": fingerprint(cases),
        "chunk_count": len(corpus), "depth": DEPTH, "categories": dict(Counter(c["category"] for c in cases)),
        "metrics": stats, "rows": rows,
    }
    write_json(output, report)
    for name, entry in stats.items():
        print(name, f"{entry['complete']}/{entry['n']}", "multi", entry["multi_complete"],
              "cross", entry["cross_complete"], "recall", entry["recall"], "MRR", entry["mrr"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SETS)
    parser.add_argument("--index", default=str(POLICY_INDEX_DIR))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    benchmark(args.split, args.index, args.output or PROJECT_ROOT / "reports/local" / f"{args.split}.json")
