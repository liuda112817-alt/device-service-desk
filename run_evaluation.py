import os
import json
import logging

from policy_qa import answer_policy_question

logger = logging.getLogger(__name__)


def print_evidence(chunks):
    for idx, chunk in enumerate(chunks, 1):
        source = chunk["metadata"]["source"]
        section = chunk["metadata"]["section"]
        print(f"  [{idx}] {source} -> {section}")

def evaluate_policy_qa():
    # 配置路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, "tests", "data", "policy_qa.json")
    persist_dir = os.path.join(base_dir, "data", "policy_chroma")

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"找不到测试集文件: {json_path}")
    
    with open(json_path, "r", encoding="utf-8-sig") as f:
        test_cases = json.load(f)

    logger.info(f" 成功加载 {len(test_cases)} 条测试用例，开始端到端评测...\n")

    for case in test_cases:
        q_id = case["id"]
        question = case["question"]
        answerable = case["answerable"]
        expected_points = case["expected_points"]

        print("=" * 80)
        print(f" 题目编号: {q_id}")
        print(f" 用户问题: {question}")
        print(f" 资料是否有答案: {'有' if answerable else '无 (考察抗幻觉)'}")
        print(f" 预期要点: {' | '.join(expected_points)}")

        # 使用实际问答流程，展示本次真正送给模型的条款。
        try:
            answer = answer_policy_question(question, persist_dir, show_evidence=print_evidence)
            print(f"\n DeepSeek 实际回答:\n{answer}\n")
        except Exception as e:
            logger.exception(f"评测 {q_id} 时发生异常")
            print(f" 发生错误: {e}\n")

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING) # 屏蔽中间过程 INFO 日志，保持页面整洁
    evaluate_policy_qa()
