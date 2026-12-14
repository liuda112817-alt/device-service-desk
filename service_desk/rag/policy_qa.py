import os
import logging
from time import perf_counter
from typing import Callable
from uuid import uuid4
from dotenv import load_dotenv

from langchain_deepseek import ChatDeepSeek

from service_desk.model_observability import observe_model_call
from service_desk.paths import ENV_FILE
from service_desk.rag.policy_reranking import rerank_policy_chunks
from service_desk.rag.policy_retrieval import retrieve_policy_chunks

logger = logging.getLogger(__name__)
model_logger = logging.getLogger("uvicorn.error.policy_qa")

# 参数在开发集上选择，评测另保留旧版向量 3→2 作为对照。
CANDIDATE_COUNT = 8
EVIDENCE_COUNT = 3

_llm_instance = None


def get_llm() -> ChatDeepSeek:
    """获取全局唯一的 DeepSeek 模型实例（懒加载）"""
    global _llm_instance
    if _llm_instance is None:
        load_dotenv(ENV_FILE)
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise RuntimeError("未找到 DEEPSEEK_API_KEY，请检查 .env 文件")

        logger.info("正在初始化 DeepSeek 模型 (deepseek-chat)...")
        _llm_instance = ChatDeepSeek(
            model="deepseek-chat",
            temperature=0,
            timeout=30.0,
            max_retries=1,
        )
    return _llm_instance

# 真实的生成函数（对外暴露）
def generate(prompt: str, *, trace_id: str | None = None) -> str:
    """
    接收 Prompt，调用 DeepSeek 并返回生成的字符串。
    """
    llm = get_llm()
    trace_id = trace_id or str(uuid4())
    with observe_model_call(model_logger, trace_id=trace_id, stage="policy_qa") as call:
        try:
            call.response = llm.invoke(prompt)
        except Exception as exc:
            raise RuntimeError("大模型生成失败") from exc

        content = call.response.content
        if not isinstance(content, str):
            raise RuntimeError("大模型未返回文本回答")
        content = content.strip()
        if not content:
            raise RuntimeError("大模型返回了空回答")
    return content

def answer_policy_question(
    question: str,
    persist_dir: str,
    generate: Callable[[str], str] = generate,
    *,
    show_evidence: Callable[[list[dict]], None] | None = None,
    show_candidates: Callable[[list[dict]], None] | None = None,
    legacy: bool = False,
    trace_id: str | None = None,
) -> str:
    """
    基于政策条款回答问题（RAG 主流程）。
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空")
    question = question.strip()

    # 首先按用户问题取候选，再将重排后的证据交给生成模型。
    started = perf_counter()
    candidates = retrieve_policy_chunks(
        question, persist_dir, top_k=3 if legacy else CANDIDATE_COUNT, hybrid=not legacy,
    )
    recalled = perf_counter()
    if show_candidates is not None:
        show_candidates(candidates)

    if not candidates:
        logger.warning("未检索到任何相关条款。")
        return "抱歉，在现有资料库中未找到相关依据，无法回答该问题。"

    top_chunks = rerank_policy_chunks(question, candidates, top_n=2 if legacy else EVIDENCE_COUNT)
    logger.info(
        "policy_retrieval | trace_id=%s | mode=%s | candidates=%d | evidence=%d | retrieve_ms=%.1f | rerank_ms=%.1f",
        trace_id or "-", "legacy" if legacy else "hybrid", len(candidates), len(top_chunks),
        (recalled - started) * 1000, (perf_counter() - recalled) * 1000,
    )
    if show_evidence is not None:
        show_evidence(top_chunks)

    return generate(build_prompt(question, top_chunks))


def build_prompt(question: str, top_chunks: list[dict]) -> str:
    """线上问答与离线回放共用同一提示词。引用编号对应本次最终送入的证据顺序。"""
    # 组装 Context（条款内容）
    context_blocks = []
    for idx, chunk in enumerate(top_chunks, 1):
        source = chunk["metadata"]["source"]
        section = chunk["metadata"]["section"]
        text = chunk["text"]

        # 按照要求格式：编号、文件名、条款标题、完整正文
        block = f"[{idx}] 来源：{source} | {section}\n正文：\n{text}"
        context_blocks.append(block)

    context_str = "\n\n".join(context_blocks)

    # 构建 Prompt
    prompt = f"""你是一个严谨的设备服务台政策助手。请严格根据下面提供的政策条款来回答用户问题。

【约束条件】
1. 仅依据【政策条款】回答。用条款中的明确条件判断用户情形。“仅限”“只能”排除范围外的情形，即使条款没有逐字列举该情形，也可据此给出结论。
2. 先回答用户问的事项。补充内容限于当前业务情形，以及条款明确给出的、能帮助达成同一目标的后续选项。说明后续选项的适用条件和期限。省略只适用于其他业务场景的规则。
3. 回答金额、时间或方式之前，先核对问题预设的行为和处理方式是否有条款依据。发起申请、核验或处理流程，只能说明有这一步。若条款未确定结果或具体处理方式，应先说明这一点，再说明金额或时限是否有依据。
4. 使用 (来源：[编号]) 标注直接支持回答的条款。只有回答用户明确问到的事项仍缺必要信息时，才用“提供的条款未说明……”指出具体缺口。已根据条款得出的结论，不要再说该事项未说明。

【政策条款】
{context_str}

【用户问题】
{question}

【你的回答】"""
    return prompt
