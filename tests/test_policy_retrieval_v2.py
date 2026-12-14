"""离线核对检索规则、指标口径和题集分组，不启动 Chroma 或下载模型。"""

from evaluations.compare_retrieval import metrics, read_cases
from service_desk.paths import POLICY_DOCS_DIR
from service_desk.rag.hybrid import bm25, fuse, tokenize
from service_desk.rag.policy_documents import corpus_digest, load_policy_chunks


def test_tokenize_keeps_fault_codes_and_state_names():
    assert tokenize("打印机 PR 报 P-01，IN_PROGRESS") == [
        "打印", "印机", "pr", "报", "p-01", "in_progress",
    ]


def test_bm25_distinguishes_device_series_and_excludes_zero_scores():
    corpus = [
        {"chunk_id": "other", "text": "屏幕闪烁"},
        {"chunk_id": "projector", "text": "PJ P-01"},
        {"chunk_id": "printer", "text": "PR P-01"},
        {"chunk_id": "paper", "text": "PR P-10"},
    ]
    rows = bm25("PR P-01", corpus, top_k=4)
    assert rows[0]["chunk_id"] == "printer"
    assert {row["chunk_id"] for row in rows} == {"printer", "projector", "paper"}
    assert bm25("P-02", corpus, top_k=4) == []


def test_rrf_merges_shared_chunk_before_cutoff_and_breaks_ties_stably():
    # 两路都排第二的条款应排到首位，其余同分时向量候选优先。
    dense = [{"chunk_id": "a"}, {"chunk_id": "b"}]
    lexical = [{"chunk_id": "c", "bm25_score": 1000}, {"chunk_id": "b", "bm25_score": 1}]
    assert [c["chunk_id"] for c in fuse(dense, lexical, 4)] == ["b", "a", "c"]
    assert [c["chunk_id"] for c in fuse(dense, lexical, 2)] == ["b", "a"]


def test_metrics_distinguish_complete_evidence_macro_recall_and_first_hit():
    a, b, c = "借用::对象", "借用::期限", "归还::时点"
    rows = [
        {"required": [a], "ranked": [b, a]},
        {"required": [b, c], "ranked": [a, c, b]},
        {"required": [a, b], "ranked": [b, a]},
        {"required": [c], "ranked": [a, b, c]},
        {"required": [], "ranked": [a, b]},
    ]
    stats = metrics(rows, "ranked", 2)
    # 超出前两名的证据不能计入；资料不足题不进入任何检索指标的分母。
    assert (stats["n"], stats["complete"]) == (4, 2)
    assert (stats["multi_n"], stats["multi_complete"]) == (2, 1)
    assert (stats["cross_n"], stats["cross_complete"]) == (1, 0)
    assert stats["recall"] == (1 + 0.5 + 1 + 0) / 4
    assert stats["mrr"] == (0.5 + 0.5 + 1 + 0) / 4


def test_dev_and_test_are_disjoint_and_cover_difficult_cases():
    chunks = load_policy_chunks(str(POLICY_DOCS_DIR))
    dev, test = read_cases("dev", chunks), read_cases("test", chunks)
    for cases in (dev, test):
        evidence = [row["expected_evidence"] for row in cases]
        assert any(len(refs) >= 3 for refs in evidence)
        assert any(len({ref["source"] for ref in refs}) > 1 for refs in evidence)
        assert any(row["category"] == "unanswerable" for row in cases)
    assert {r["id"] for r in dev}.isdisjoint(r["id"] for r in test)
    questions = ["".join(r["question"].split()).casefold() for r in dev + test]
    assert len(set(questions)) == len(questions)


def test_corpus_digest_ignores_read_order_but_tracks_policy_edits():
    a = {"chunk_id": "a", "text": "借用", "metadata": {"source": "借用", "section": "对象"}}
    b = {"chunk_id": "b", "text": "归还", "metadata": {"source": "归还", "section": "期限"}}
    digest = corpus_digest([a, b])
    assert corpus_digest([b, {**a, "metadata": {"section": "对象", "source": "借用"}}]) == digest
    assert corpus_digest([a, {**b, "text": "退还"}]) != digest
    assert corpus_digest([a, {**b, "metadata": {**b["metadata"], "section": "范围"}}]) != digest


def test_policy_path_keeps_three_evidence_items_and_original_order(monkeypatch):
    """最小回归：在职资格、审批与期限三条都应交给生成器，引用序号与 API 来源一致。"""
    from service_desk.rag import policy_qa

    corpus = load_policy_chunks(str(POLICY_DOCS_DIR))
    rows = [c for c in corpus if c["metadata"]["source"] == "借用规则.md"][:3]
    requests = []

    def retrieve(question, persist_dir, *, top_k, hybrid):
        requests.append((top_k, hybrid))
        return rows

    monkeypatch.setattr(policy_qa, "retrieve_policy_chunks", retrieve)
    monkeypatch.setattr(policy_qa, "rerank_policy_chunks", lambda q, pool, top_n: pool[::-1][:top_n])
    for legacy, count in ((False, 3), (True, 2)):
        shown = []
        prompt = policy_qa.answer_policy_question(
            "借用审批和期限", "unused", lambda s: s, show_evidence=shown.extend, legacy=legacy,
        )
        assert shown == rows[::-1][:count]
        for i, chunk in enumerate(shown, 1):
            assert f"[{i}] 来源：借用规则.md | {chunk['metadata']['section']}" in prompt
    assert requests == [(8, True), (3, False)]


def test_reindex_replaces_renamed_clause_and_updates_digest(tmp_path, monkeypatch):
    """使用临时 Chroma 和固定向量检查删除、重命名以及重复入库，不访问生产索引。"""
    import numpy as np
    from service_desk.rag import policy_index
    from service_desk.rag.policy_retrieval import open_collection, indexed_chunks

    class Encoder:
        def encode(self, docs, **kwargs):
            vectors = np.zeros((len(docs), 512), dtype=np.float32)
            vectors[:, 0] = 1
            return vectors

    monkeypatch.setattr(policy_index, "get_encoder", Encoder)
    docs = tmp_path / "docs"
    docs.mkdir()
    index = str(tmp_path / "chroma")
    file = docs / "测试.md"
    file.write_text("# 规则\n## 旧标题\n旧正文\n## 另一条\n将被移除", encoding="utf-8")
    policy_index.ingest_policy_index(str(docs), index)
    file.write_text("# 规则\n## 新标题\n新正文", encoding="utf-8")
    policy_index.ingest_policy_index(str(docs), index)
    policy_index.ingest_policy_index(str(docs), index)
    collection = open_collection(index)
    assert indexed_chunks(collection) == load_policy_chunks(str(docs))
    assert collection.metadata["chunk_count"] == 1
    assert collection.metadata["corpus_sha256"] == corpus_digest(indexed_chunks(collection))
