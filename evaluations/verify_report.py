"""离线复核发布的语料指纹、逐题排名、模型回答及评分，无需模型权重或 API Key。"""

import json
import math
import statistics
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluations.compare_retrieval import SETS, fingerprint, metrics, read_cases
from evaluations.evaluate_policy_qa_extended import answer_digest, evidence_refs, score
from service_desk.paths import POLICY_DOCS_DIR, PROJECT_ROOT
from service_desk.rag.policy_documents import corpus_digest, load_policy_chunks

REPORT = PROJECT_ROOT / "reports/rag_v2"


def read(name):
    return json.loads((REPORT / f"{name}.json").read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    corpus = load_policy_chunks(str(POLICY_DOCS_DIR))
    digest = corpus_digest(corpus)
    chunks = {c["chunk_id"]: c for c in corpus}
    for split in SETS:
        dataset = read_cases(split, corpus)
        retrieval = read(split)
        rows = retrieval["rows"]
        check(retrieval["corpus_sha256"] == digest, f"{split} 语料变更")
        check(retrieval["cases_sha256"] == fingerprint(dataset), f"{split} 题集变更")
        for item, row in zip(dataset, rows, strict=True):
            required = {f"{e['source']}::{e['section']}" for e in item["expected_evidence"]}
            check(row["id"] == item["id"] and set(row["required"]) == required, item["id"])
        for key, stats in retrieval["metrics"].items():
            name, k = key.split("@")
            check(metrics(rows, name, int(k)) == stats, f"{split} {key} 汇总不符")
        print(split, "旧版→新版完整证据", *(retrieval["metrics"][key]["complete"]
                                              for key in ("legacy@2", "rrf_ce@3")))
        if split == "dev":
            continue
        for prefix, method, k in ([("baseline", "legacy", 2)] if split == "test" else []) + [(split, "rrf_ce", 3)]:
            result = read(prefix + "_answers")
            check(result["corpus_sha256"] == digest and result["cases_sha256"] == fingerprint(dataset), prefix)
            ranks = {row["id"]: row[method][:k] for row in rows}
            check(result["strategy"] == method and result["rankings_sha256"] == fingerprint(ranks), prefix)
            for case, answer in zip(dataset, result["cases"], strict=True):
                check(all(answer[field] == value for field, value in case.items()), case["id"])
                check(answer["answer_sha256"] == answer_digest(answer["answer"]), case["id"])
                check(evidence_refs([chunks[x] for x in ranks[case["id"]]]) == answer["evidence"], case["id"])
            with TemporaryDirectory() as tmp:
                args = Namespace(results=REPORT / f"{prefix}_answers.json",
                                 reviews=REPORT / f"{prefix}_reviews.json", output=Path(tmp) / "summary.json")
                score(args)
                check(json.loads(args.output.read_text(encoding="utf-8")) == read(prefix + "_summary"), prefix)
            tokens = [sum(row[key] for row in result["cases"] if row[key] is not None)
                      for key in ("input_tokens", "output_tokens")]
            print(prefix, "输入/输出 Token 合计", *tokens)

    timing = read("timing")
    check(timing["corpus_sha256"] == digest, "计时语料变更")
    for method, k in (("legacy", 2), ("rrf_ce", 3)):
        times = [r for r in timing["rows"] if r["strategy"] == method]
        expected = read("test")["rows"]
        for record, row in zip(times, expected, strict=True):
            check(record["id"] == row["id"] and record["evidence"] == row[method][:k],
                  f"计时路径证据不符 {record['id']}")
        values = sorted(r["ms"] for r in times)
        print(method, "P50/P95 (ms)", statistics.median(values), values[math.ceil(.95 * len(values)) - 1])


if __name__ == "__main__":
    verify()
