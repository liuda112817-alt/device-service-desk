"""用指定检索记录回放真实模型回答，不把标准答案或评分信息发给模型。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from evaluations.compare_retrieval import fingerprint, read_cases
from evaluations.evaluate_policy_qa_extended import answer_digest, evidence_refs, write_json
from service_desk.paths import POLICY_DOCS_DIR
from service_desk.rag.policy_documents import corpus_digest, load_policy_chunks
from service_desk.rag.policy_qa import EVIDENCE_COUNT, build_prompt, get_llm

DEPTHS = {"legacy": 2, "rrf_ce": EVIDENCE_COUNT}


def replay(source: Path, strategy: str, output: Path):
    report = json.loads(source.read_text(encoding="utf-8"))
    chunks = load_policy_chunks(str(POLICY_DOCS_DIR))
    cases = read_cases(report["split"], chunks)
    if report["corpus_sha256"] != corpus_digest(chunks) or report["cases_sha256"] != fingerprint(cases):
        raise ValueError("语料或题目已变，请重新生成检索记录")
    by_id = {c["chunk_id"]: c for c in chunks}
    rankings = {r["id"]: r[strategy][:DEPTHS[strategy]] for r in report["rows"]}
    llm = get_llm()
    config = {
        "split": report["split"], "strategy": strategy, "case_count": len(cases),
        "answer_model": llm.model, "temperature": llm.temperature,
        "corpus_sha256": report["corpus_sha256"], "cases_sha256": report["cases_sha256"],
        "rankings_sha256": fingerprint(rankings), "prompt_sha256": fingerprint(build_prompt("", [])),
    }
    saved = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {**config, "cases": []}
    if {k: v for k, v in saved.items() if k != "cases"} != config:
        raise ValueError("已有结果与本次配置不一致，请更换输出路径")
    # 中途超时后可复用同一输出文件，只续跑未完成的题，避免重复计费。
    completed = saved["cases"]
    if len(completed) > len(cases):
        raise ValueError("已有结果条数异常")
    for i, case in enumerate(cases):
        evidence = [by_id[key] for key in rankings[case["id"]]]
        prompt = build_prompt(case["question"], evidence)
        if i < len(completed):
            row = completed[i]
            if (row["id"] != case["id"] or row["prompt_sha256"] != fingerprint(prompt)
                    or answer_digest(row["answer"]) != row["answer_sha256"]):
                raise ValueError(f"已有记录不匹配：{case['id']}")
            continue
        started = perf_counter()
        response = llm.invoke(prompt)
        answer = response.text.strip()
        if not answer:
            raise RuntimeError(f"模型未返回文本：{case['id']}")
        usage = response.usage_metadata or {}
        completed.append({
            **case, "evidence": evidence_refs(evidence), "prompt_sha256": fingerprint(prompt),
            "answer": answer, "answer_sha256": answer_digest(answer),
            "generation_ms": round((perf_counter() - started) * 1000, 1),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
        })
        write_json(output, saved)
        print(strategy, case["id"], len(completed), "/", len(cases), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="compare_retrieval 生成的 JSON")
    parser.add_argument("strategy", choices=DEPTHS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.source, args.strategy, args.output)
