"""Capture policy QA outputs and score a review of those exact outputs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from service_desk.paths import POLICY_DOCS_DIR, POLICY_INDEX_DIR, PROJECT_ROOT
CATEGORIES = {"answerable", "partially_answerable", "unanswerable"}


def evidence_keys(evidence):
    return {(item["source"], item["section"]) for item in evidence}


def evidence_refs(chunks):
    return [
        {key: chunk["metadata"][key] for key in ("source", "section")}
        for chunk in chunks
    ]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_cases(path, valid_evidence):
    cases = json.loads(path.read_text(encoding="utf-8"))
    ids, questions = set(), set()
    if not isinstance(cases, list) or not cases:
        raise ValueError("题集必须是非空数组")
    for case in cases:
        case_id = case["id"]
        question = case["question"].strip()
        if not question or question in questions or case_id in ids:
            raise ValueError(f"{case_id} 的问题为空或与其他题重复")
        ids.add(case_id)
        questions.add(question)
        category = case["category"]
        evidence = evidence_keys(case["expected_evidence"])
        if category not in CATEGORIES or bool(evidence) != (category != "unanswerable"):
            raise ValueError(f"{case_id} 的类别或证据不符合标注规则")
        if evidence - valid_evidence or len(evidence) != len(case["expected_evidence"]):
            raise ValueError(f"{case_id} 含有无效或重复的证据")
        points = case["expected_points"]
        if not points or any(not isinstance(point, str) or not point.strip() for point in points):
            raise ValueError(f"{case_id} 缺少可评分的要点")
    return cases


def coverage(expected, retrieved):
    if not expected:
        return None
    recovered = len(expected & evidence_keys(retrieved))
    if recovered == len(expected):
        return "complete"
    return "partial" if recovered else "miss"


def capture(args):
    from service_desk.rag.policy_documents import load_policy_chunks
    from service_desk.rag.policy_qa import answer_policy_question, get_llm
    from service_desk.rag.policy_reranking import rerank_policy_chunks
    from service_desk.rag.policy_retrieval import retrieve_policy_chunks

    known = evidence_keys(evidence_refs(load_policy_chunks(str(POLICY_DOCS_DIR))))
    cases = load_cases(args.cases, known)
    persist_dir = str(args.index)
    report = {
        "case_count": len(cases),
        "categories": dict(Counter(case["category"] for case in cases)),
        "retrieval_metrics": {},
        "answer_model": None if args.retrieval_only else get_llm().model,
        "cases": [],
    }
    for case in cases:
        started = perf_counter()
        candidates, sent_chunks = [], []
        if args.retrieval_only:
            candidates.extend(retrieve_policy_chunks(case["question"], persist_dir, top_k=3))
            sent_chunks.extend(rerank_policy_chunks(case["question"], candidates, top_n=2))
            answer = None
        else:
            answer = answer_policy_question(
                case["question"], persist_dir,
                show_candidates=candidates.extend, show_evidence=sent_chunks.extend, legacy=True,
            )

        dense, reranked = evidence_refs(candidates), evidence_refs(sent_chunks)
        expected = evidence_keys(case["expected_evidence"])
        row = {
            **case,
            "dense_top_3": dense,
            "reranked_top_2": reranked,
            "coverage": {
                "dense_top_3": coverage(expected, dense),
                "dense_top_2": coverage(expected, dense[:2]),
                "reranked_top_2": coverage(expected, reranked),
            },
            "answer": answer,
            "answer_sha256": answer_digest(answer) if answer is not None else None,
            "elapsed_ms": round((perf_counter() - started) * 1000, 1),
        }
        report["cases"].append(row)
        print(f"{case['id']} ({len(report['cases'])}/{len(cases)})", flush=True)
        # Preserve captured answers if an API request fails partway through the set.
        write_json(args.output, report)

    for metric in ("dense_top_3", "dense_top_2", "reranked_top_2"):
        observations = [
            row["coverage"][metric] for row in report["cases"]
            if row["coverage"][metric] is not None
        ]
        counts = Counter(observations)
        report["retrieval_metrics"][metric] = {
            "evidence_case_count": len(observations),
            **{label: counts[label] for label in ("complete", "partial", "miss")},
        }
    write_json(args.output, report)
    print(json.dumps(report["retrieval_metrics"], ensure_ascii=False))


def answer_digest(answer):
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()


def score(args):
    report = json.loads(args.results.read_text(encoding="utf-8"))
    reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
    cases = report["cases"]
    ids = {row["id"] for row in cases}
    if len(ids) != report["case_count"] or ids != reviews.keys():
        raise ValueError("评审记录必须与完整运行结果中的 ID 一一对应")

    summary = {}
    for row in cases:
        review = reviews[row["id"]]
        if row["answer"] is None or review["answer_sha256"] != answer_digest(row["answer"]):
            raise ValueError(f"{row['id']} 的评审记录不对应这次实际回答")
        missing = review["missing_points"]
        if (not isinstance(missing, list) or
                any(type(i) is not int or not 1 <= i <= len(row["expected_points"]) for i in missing)
                or len(missing) != len(set(missing))):
            raise ValueError(f"{row['id']} 的漏答要点编号无效")
        citation_ok = review["citations_supported"]
        if bool(row["expected_evidence"]) != isinstance(citation_ok, bool):
            raise ValueError(f"{row['id']} 的引用评分应为布尔值或不适用")
        if not row["expected_evidence"] and citation_ok is not None:
            raise ValueError(f"{row['id']} 的引用评分应为 null")
        unsupported = review["unsupported_claim"]
        if unsupported is not None and not isinstance(unsupported, str):
            raise ValueError(f"{row['id']} 的无依据断言应为文本或 null")
        category = summary.setdefault(row["category"], {
            "cases": 0, "all_points_met": 0, "citations_supported": 0,
            "unsupported_answer_count": 0, "full_pass": 0,
        })
        category["cases"] += 1
        category["all_points_met"] += int(not missing)
        category["citations_supported"] += int(citation_ok is True)
        category["unsupported_answer_count"] += int(unsupported is not None)
        category["full_pass"] += int(not missing and citation_ok is not False and unsupported is None)

    write_json(args.output, summary)
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("capture")
    run.add_argument("--cases", type=Path, default=PROJECT_ROOT / "tests" / "data" / "policy_qa_extended.json")
    run.add_argument("--index", type=Path, default=POLICY_INDEX_DIR)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--retrieval-only", action="store_true")
    run.set_defaults(handler=capture)
    grade = commands.add_parser("score")
    grade.add_argument("--results", type=Path, required=True)
    grade.add_argument("--reviews", type=Path, required=True)
    grade.add_argument("--output", type=Path, required=True)
    grade.set_defaults(handler=score)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
