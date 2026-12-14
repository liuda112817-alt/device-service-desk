import logging
from sentence_transformers import CrossEncoder
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# 保存首次调用时加载的模型，同一进程内复用。
_reranker_model = None

def get_reranker_model():
    global _reranker_model
    if _reranker_model is None:
        model_name = "BAAI/bge-reranker-base"
        logger.info(f"正在加载重排模型: {model_name} (首次加载可能较慢)...")
        _reranker_model = CrossEncoder(model_name)
    return _reranker_model

def rerank_policy_chunks(question: str, candidates: List[Dict[str, Any]], top_n: int = 2) -> List[Dict[str, Any]]:
    """
    使用 CrossEncoder 对召回的候选文档进行重排。
    """
    if not candidates:
        return []
    if not isinstance(question, str) or not question.strip():
        raise ValueError("重排问题不能为空或全为空白")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n 必须是大于或等于 1 的整数")
    
    # 构造问题与文档的配对列表
    # CrossEncoder 需要 [[问题1, 文档1], [问题1, 文档2], ...]
    pairs = [(question.strip(), candidate["text"]) for candidate in candidates]

    # 批量预测得分
    model = get_reranker_model()
    logger.info(f"正在对 {len(pairs)} 个候选文档进行 CrossEncoder 重排打分...")

    # predict 返回的是一个 float 类型的 numpy 数组，分数越高表示越相关
    scores = model.predict(pairs)
    if len(scores) != len(candidates):
        raise RuntimeError("重排模型返回的分数数量与候选数量不一致")

    # 将分数附着到候选文档的副本上
    # 注意：不要修改原 candidates 列表，使用 .copy() 保证函数无副作用
    scored_candidates = []
    for i, candidate in enumerate(candidates):
        item_copy = candidate.copy()
        # 将分数保留为普通 float，而不是 numpy.float32，方便后续序列化
        item_copy["rerank_score"] = float(scores[i])
        # 原有的 distance 已经被保留在 item_copy 中
        scored_candidates.append(item_copy)
    
    # 按 rerank_score 从高到低排序
    scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

    # 截取前 top_n 条返回
    return scored_candidates[:top_n]