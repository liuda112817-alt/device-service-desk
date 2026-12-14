# 政策问答扩展评测

> 历史快照，使用当时的三份制度。新制度、新题集及评测入口见 [现行实验](../rag_v2/README.md)。下方原版复跑命令仅适用于 Git 提交 f14f7d9。

验证时间 2026-12-08。语料为仓库的三份演示政策。检索使用 BGE-small-zh-v1.5、Chroma 与 BGE-reranker-base，回答由项目现有 DeepSeek API 模型 `deepseek-chat` 生成。脚本记录实际模型回答和送给模型的条款。

## 样本与判分

- [原 10 道回归题](../../tests/data/policy_qa.json) 保留原样，原统计按可答题的任一证据命中计算。
- [6 道试跑题](../../tests/data/policy_qa_pilot.json) 用于检查分类和评分。其中有历史场景的改写，单列 [试跑记录](pilot.json) 和 [试跑评分](pilot_summary.json)。
- [新增 40 道题](../../tests/data/policy_qa_extended.json) 包含 25 道可回答、5 道部分可回答、10 道资料不足。题干和证据依据仓库内的政策设计，并在本次模型运行前确定。
- 「全证据命中」表示该题所有必需条款都在候选内，找到其中一部分记为部分命中。资料不足题没有必需证据，检索指标的分母为其余 30 道。
- 回答采用人工规则逐题审阅，本次由 Codex 对照原文、标准要点和回答逐条判分。记录漏答要点的编号、引用是否能支持回答，以及是否出现无依据断言。满分要求适用的检查全部通过。资料不足题仅按边界表达与无依据断言评分，引用项记为不适用。审阅结果通过回答 SHA-256 关联到实际运行文本，复算无需再次调用模型。

## 结果

| 检索阶段 | 全部命中 | 部分命中 | 未命中 |
| --- | ---: | ---: | ---: |
| 向量召回 Top-3 | 28/30 | 2/30 | 0/30 |
| 向量召回 Top-2 | 26/30 | 3/30 | 1/30 |
| 重排后 Top-2 | 27/30 | 3/30 | 0/30 |

| 问题类型 | 题量 | 要点全部满足 | 引用合格 | 严格通过 |
| --- | ---: | ---: | ---: | ---: |
| 可回答 | 25 | 19 | 22 | 18 |
| 部分可回答 | 5 | 5 | 4 | 4 |
| 资料不足 | 10 | 10 | 不适用 | 10 |
| 合计 | 40 | 34 | 26/30 | 32 |

原始数据在 [逐题检索与回答](results.json)、[逐题评分](results_reviews.json) 和 [汇总](summary.json)。结果适用于这组三份政策上的样本和本次配置。10 道资料不足题均正确交代了缺口。新增题集中记录到一处无依据断言。

### 代表性失败

- `eval-002`（试跑），问题同时涉及审批和借 8 天。最终只给模型送入审批条款和无关的丢失条款，回答随之漏掉 7 个自然日的上限。
- `extended-002`，模型给出空白不可提交的正确方向，却把故障提交条件错误地关联到重复故障去重条款。召回和回答引用两个维度均可独立复核。
- `extended-025`，归还条款进入上下文，续借期限条款未进入 Top-2，回答只完成了归还判断。
- `extended-026`，模型已经看到报修主体和工单状态两条，结论和缺口表达正确，但把主体条款标成了工单状态的编号。这条属于生成阶段的引用错误。
- `extended-016`，条款规定项目延期时的续借申请时间，模型额外推断续借只能用于项目延期。该断言在政策原文中缺少依据。

## 复跑

从仓库根目录执行。首次使用时按首页说明配置模型密钥，并用 `python policy_index.py` 生成本地索引。

```bash
python evaluate_policy_qa_extended.py capture --cases tests/data/policy_qa_pilot.json --output reports/local/policy_pilot.json
python evaluate_policy_qa_extended.py capture --output reports/local/policy_qa.json
python evaluate_policy_qa_extended.py capture --retrieval-only --output reports/local/policy_retrieval.json
python evaluate_policy_qa_extended.py score --results reports/policy_qa_extended/results.json --reviews reports/policy_qa_extended/results_reviews.json --output reports/local/policy_summary.json
```

检索模式可在模型权重已缓存时离线运行。新生成的回答根据同一评分口径重新审阅，原评审记录适用于对应的回答快照。
