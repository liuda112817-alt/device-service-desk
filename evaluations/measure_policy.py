"""单请求串行测量生产问答路径，保留召回、重排、提示词构造，跳过外部生成。"""

import argparse
import platform
from pathlib import Path
from time import perf_counter

from evaluations.compare_retrieval import read_cases
from evaluations.evaluate_policy_qa_extended import write_json
from service_desk.paths import POLICY_DOCS_DIR, POLICY_INDEX_DIR
from service_desk.rag.policy_documents import corpus_digest, load_policy_chunks
from service_desk.rag.policy_qa import answer_policy_question


def measure(output: Path):
    import torch
    chunks = load_policy_chunks(str(POLICY_DOCS_DIR))
    cases = read_cases("test", chunks)
    rows = []
    for legacy in (True, False):
        answer_policy_question("设备维修后如何验收？", str(POLICY_INDEX_DIR), lambda _: "", legacy=legacy)
    for index, case in enumerate(cases):
        # 交替执行顺序，减少机器热身和背景任务的影响。
        for legacy in ((True, False) if index % 2 == 0 else (False, True)):
            selected = []
            start = perf_counter()
            answer_policy_question(case["question"], str(POLICY_INDEX_DIR), lambda _: "",
                                   show_evidence=selected.extend, legacy=legacy)
            rows.append({
                "id": case["id"], "strategy": "legacy" if legacy else "rrf_ce",
                "ms": round((perf_counter() - start) * 1000, 2),
                "evidence": [c["chunk_id"] for c in selected],
            })
    write_json(output, {
        "corpus_sha256": corpus_digest(chunks), "os": platform.system(),
        "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available(),
        "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    measure(parser.parse_args().output)
