import os
from functools import lru_cache
import logging
import chromadb
from chromadb.errors import NotFoundError
from typing import List, Dict, Any

from service_desk.paths import POLICY_INDEX_DIR
from service_desk.rag.hybrid import bm25, fuse

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-zh-v1.5"


@lru_cache(maxsize=1)
def get_encoder():
    """编码器在首次查询时加载，后续问题复用同一实例。"""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def open_collection(persist_dir: str):
    """对查询和实验复用同一套向量库配置检查。"""
    if not os.path.isfile(os.path.join(persist_dir, "chroma.sqlite3")):
        raise FileNotFoundError(f"未找到 Chroma 本地索引: {persist_dir}，请先完成入库。")

    logger.info(f"连接到向量库: {persist_dir}")
    client = chromadb.PersistentClient(path=persist_dir)
    collection_name = "device_policies"

    try:
        collection = client.get_collection(name=collection_name, embedding_function=None)
    except NotFoundError as exc:
        raise RuntimeError(f"集合 '{collection_name}' 不存在，请先完成入库。") from exc

    if not collection.count():
        raise RuntimeError(f"集合 '{collection_name}' 为空，请先完成入库。")

    # 核对向量库配置（确保查询和入库使用的是同一套参数）
    meta = collection.metadata or {}
    model_name = MODEL_NAME
    if meta.get("model_name") != model_name:
        raise ValueError(f"模型配置不一致！库中为: {meta.get('model_name')}，当前代码要求: {model_name}")
    if meta.get("dimension") != 512:
        raise ValueError(f"向量维度不一致！库中为: {meta.get('dimension')}，当前代码要求: 512")
    if str(meta.get("normalized")) != "True":
        raise ValueError("归一化配置不一致！要求必须为 True")
    distance = (collection.configuration.get("hnsw") or {}).get("space")
    if distance != "cosine":
        raise ValueError(f"距离度量不一致！库中为: {distance}，当前代码要求: cosine")

    return collection


def indexed_chunks(collection) -> list[dict]:
    """从同一份 Chroma 快照取词法检索所需正文，避免另建易过期的词表文件。"""
    rows = collection.get(include=["documents", "metadatas"])
    return [
        {"chunk_id": key, "text": doc, "metadata": meta}
        for key, doc, meta in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True)
    ]


def retrieve_policy_chunks(question: str, persist_dir: str, top_k: int = 3, *, hybrid: bool = False) -> List[Dict[str, Any]]:
    """
    接收用户问题，从 Chroma 向量库召回最相似的政策条款。
    """
    # 输入校验与索引检查
    if not isinstance(question, str) or not question.strip():
        raise ValueError("查询问题不能为空或全为空格")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k 必须是大于或等于 1 的整数")

    question = question.strip()

    collection = open_collection(persist_dir)
    chunk_count = collection.count()
    # 编码问题（带 BGE 检索前缀）
    model = get_encoder()

    # 按 BGE 对短问题检索长文档的推荐，为问题加上检索提示。
    instruction = "为这个句子生成表示以用于检索相关文章："
    query_text = instruction + question

    logger.info("正在计算问题向量...")
    # 单元素列表编码，形状为 (1, 512)
    query_embedding = model.encode([query_text], normalize_embeddings=True)

    if query_embedding.shape != (1, 512):
        raise ValueError(f"问题向量维度错误！预期 (1, 512)，实际得到 {query_embedding.shape}")

    # 查找最近的切块
    # 确保召回的条数不超过库里的实际总数
    actual_top_k = min(top_k, chunk_count)
    logger.info(f"正在检索 Top-{actual_top_k} 相似条款...")

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=actual_top_k,
        include=["documents", "metadatas", "distances"] # 不需要返回 embeddings，节省带宽
    )

    # 组装返回结果
    # Chroma 的返回结果是按查询批次分组的（列表套列表），因为我们只传了 1 个问题，所以取 [0]
    if not results["ids"] or not results["ids"][0]:
        return []

    ids_list = results["ids"][0]
    documents_list = results["documents"][0]
    metadatas_list = results["metadatas"][0]
    distances_list = results["distances"][0]

    retrieved_chunks = []

    for i in range(len(ids_list)):
        retrieved_chunks.append({
            "chunk_id": ids_list[i],
            "text": documents_list[i],
            "metadata": metadatas_list[i],
            "distance": distances_list[i]
        })

    if hybrid:
        lexical = bm25(question, indexed_chunks(collection), top_k)
        return fuse(retrieved_chunks, lexical, top_k)
    return retrieved_chunks

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - [%(name)s] - %(message)s"
    )

    # 测试用例
    test_questions = [
        "同一台设备已有待处理工单，又出现故障，该怎么办？",
        "报修单提交之后，一般需要几天才能修好？",
    ]

    for q in test_questions:
        print(f"\n================ 提问: {q} ================")
        try:
            results = retrieve_policy_chunks(q, str(POLICY_INDEX_DIR), top_k=3)
            for rank, res in enumerate(results, 1):
                print(f"【Top {rank}】 距离: {res['distance']:.4f}")
                print(f"来源: {res['metadata']['source']} | {res['metadata']['section']}")
                # 将换行转为空格，便于在终端查看。
                clean_text = res['text'].replace('\n', ' ')
                print(f"内容: {clean_text}")
                print("-" * 30)
        except Exception as e:
            logger.exception(f"检索失败: {e}")
            raise SystemExit(1) from e
