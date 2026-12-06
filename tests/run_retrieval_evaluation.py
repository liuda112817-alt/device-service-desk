import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import json
import logging

from policy_retrieval import retrieve_policy_chunks
from policy_reranking import rerank_policy_chunks

logging.basicConfig(level=logging.WARNING)

def check_hit(chunks, expected_evidence):
    """检查 chunks 中是否命中了 expected_evidence 里的任意一条"""
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        for expected in expected_evidence:
            if meta.get("source") == expected["source"] and meta.get("section") == expected["section"]:
                return True
    return False

def get_rank(chunks, expected_evidence):
    """获取目标条款在 chunks 中的排名（从1开始），如果没找到返回 None"""
    for idx, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        for expected in expected_evidence:
            if meta.get("source") == expected["source"] and meta.get("section") == expected["section"]:
                return idx
    return None

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json_path = os.path.join(base_dir, "tests", "data", "policy_qa.json")
    persist_dir = os.path.join(base_dir, "data", "policy_chroma")

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"找不到测试集文件: {json_path}")
    
    with open(json_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)
    
    total_answerable = 0
    top3_hits = 0
    top2_hits = 0

    print("=" * 80)
    print(" 开始检索基线评测 (Top-3 召回 + Top-2 重排)")
    print("=" * 80)

    for case in test_cases:
        q_id = case["id"]
        question = case["question"]
        answerable = case["answerable"]
        expected = case["expected_evidence"]

        # 第一阶段：召回 Top-3
        candidates = retrieve_policy_chunks(question, persist_dir, top_k=3)
        recall_hit = check_hit(candidates, expected) if expected else False
        recall_rank = get_rank(candidates, expected) if expected else None

        # 第二阶段：重排 Top-2
        top_chunks = rerank_policy_chunks(question, candidates, top_n=2)
        rerank_hit = check_hit(top_chunks, expected) if expected else False
        rerank_rank = get_rank(top_chunks, expected) if expected else None

        print(f"\n {q_id} | 可回答: {answerable}")
        print(f" 问题: {question}")

        if answerable:
            total_answerable += 1
            if recall_hit: top3_hits += 1
            if rerank_hit: top2_hits += 1

            target_desc = [f"{e['source']} | {e['section']}" for e in expected]
            print(f" 目标条款: {target_desc}")
            print(f" Top-3 召回命中: {' 是' if recall_hit else ' 否'} (排名: {recall_rank if recall_rank else '未进 Top-3'})")
            print(f" Top-2 重排命中: {' 是' if rerank_hit else ' 否'} (排名: {rerank_rank if rerank_rank else '未进 Top-2'})")
        else:
            # 不可回答的题（9、10）
            print(" [特殊观察题] 目标条款不参与命中率计算")
            if q_id == "policy-009":
                print("  第 9 题召回情况：")
                for idx, c in enumerate(candidates, 1):
                    print(f"    - 候选 {idx}: {c['metadata']['source']} | {c['metadata']['section']}")
            elif q_id == "policy-010":
                print(f"  第 10 题重排情况（检查是否包含两条归还规则）：")
                found_rules = set()
                for idx, c in enumerate(top_chunks, 1):
                    src = c['metadata']['source']
                    sec = c['metadata']['section']
                    print(f"    - Top {idx}: {src} | {sec}")
                    if src == "归还规则.md":
                        if sec == "第一条 归还要求": found_rules.add("第一条")
                        if sec == "第二条 异常处理（损坏）": found_rules.add("第二条")
                
                if len(found_rules) == 2:
                    print("   成功将两条归还规则都送入上下文。")
                else:
                    print(f"   遗漏！仅包含了: {found_rules}")

    print("\n" + "=" * 80)
    print(" 最终指标汇总 (仅统计 8 道有明确答案的题)")
    print("=" * 80)
    print(f" 召回 Top-3 命中率: {top3_hits} / {total_answerable} ({(top3_hits/total_answerable)*100:.1f}%)")
    print(f" 重排 Top-2 命中率: {top2_hits} / {total_answerable} ({(top2_hits/total_answerable)*100:.1f}%)")
    print("=" * 80)

if __name__ == "__main__":
    main()