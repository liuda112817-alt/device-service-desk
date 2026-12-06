import os
import logging
import chromadb
from policy_documents import load_policy_chunks
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

def ingest_policy_index(docs_dir: str, persist_dir: str) -> None:
    """
    读取政策文档，编码并持久化到 Chroma 向量库。
    """
    logger.info(f" 读取政策文档: {docs_dir}")
    chunks = load_policy_chunks(docs_dir)
    total_chunks = len(chunks)

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    logger.info(f" 共加载 {total_chunks} 个条款切块。")

    # ---------------------------------------------------------
    # 加载 BGE 模型并编码
    # ---------------------------------------------------------
    model_name = "BAAI/bge-small-zh-v1.5"
    dimension = 512
    logger.info(f" 正在加载模型: {model_name} (首次加载可能需要几秒钟)...")
    model = SentenceTransformer(model_name)

    logger.info("正在计算归一化向量...")
    # normalize_embeddings=True 保证计算出的向量是单位长度（L2范数为1）
    embeddings_np = model.encode(documents, normalize_embeddings=True)
    # 将 numpy array 转为 list，方便 Chroma 接收
    embeddings = embeddings_np.tolist()

    # 验证向量形状
    if embeddings_np.shape != (total_chunks, dimension):
        raise ValueError(f"向量维度错误！预期 ({total_chunks}, {dimension})，实际得到 {embeddings_np.shape}")
    
    # ---------------------------------------------------------
    # 初始化 Chroma 持久化客户端
    # ---------------------------------------------------------
    # 确保存储目录存在
    os.makedirs(persist_dir, exist_ok=True)

    logger.info(f" 连接到向量库目录: {persist_dir}")
    client = chromadb.PersistentClient(path=persist_dir)
    collection_name = "device_policies"

    # 定义需要保存的集合元数据（用于核对配置）
    collection_metadata = {
        "model_name": model_name,        # 模型名称
        "dimension": dimension,          # 向量维度
        "normalized": "True",            # 归一化设置
        "chunk_count": total_chunks      # 记录切块数量方便核对
    }

    # 获取或创建集合，并校验一致性
    existing_collections  = [col.name for col in client.list_collections()]

    if collection_name in existing_collections:
        logger.info(f" 发现已有集合 '{collection_name}'，正在核对配置...")
        collection = client.get_collection(name=collection_name, embedding_function=None)
        existing_meta = collection.metadata or {}

        # 校验关键配置
        if existing_meta.get("model_name") != model_name:
            raise ValueError(f"模型配置不一致！原有: {existing_meta.get('model_name')}，当前: {model_name}")
        if existing_meta.get("dimension") != dimension:
            raise ValueError(f"向量维度不一致！原有: {existing_meta.get('dimension')}，当前: {dimension}")
        if str(existing_meta.get("normalized")) != "True":
            raise ValueError(f"归一化配置不一致！")
        distance = (collection.configuration.get("hnsw") or {}).get("space")
        if distance != "cosine":
            raise ValueError(f"距离度量不一致！原有: {distance}，当前: cosine")
        
        logger.info(" 配置校验通过，即将执行 upsert 覆盖/更新数据。")
    else:
        logger.info(f" 集合 '{collection_name}' 不存在，正在创建...")
        # embedding_function=None 关闭 Chroma 自带的默认编码
        collection = client.create_collection(
            name=collection_name,
            metadata=collection_metadata,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
    
    # 执行 Upsert (存在则更新，不存在则插入)
    logger.info(" 正在写入向量数据库...")
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    # 按切块 ID 抽查实际写入的原文、来源与向量维度。
    sample = collection.get(
        ids=ids[:1], include=["documents", "metadatas", "embeddings"],
    )
    if (sample["ids"] != ids[:1] or sample["documents"] != documents[:1]
            or sample["metadatas"] != metadatas[:1]):
        raise RuntimeError(f"入库读回校验失败：{ids[0]} 的正文或元数据不匹配")
    sample_embeddings = sample["embeddings"]
    if sample_embeddings is None or sample_embeddings.shape != (1, dimension):
        raise RuntimeError(f"入库读回校验失败：{ids[0]} 的向量维度不正确")

    logger.info(f" 成功写入 {total_chunks} 条记录！当前集合总记录数：{collection.count()}")

if __name__ == "__main__":
    DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
    PERSIST_DIR = os.path.join(os.path.dirname(__file__), "data", "policy_chroma")
    
    try:
        ingest_policy_index(DOCS_DIR, PERSIST_DIR)
        print("\n 入库流程执行完毕。")
    except Exception as e:
        print(f"\n 发生错误: {e}")
        raise SystemExit(1) from e
