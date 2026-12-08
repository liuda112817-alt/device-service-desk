# 设备服务台（device-service-desk）

IT 设备维修工单与政策问答的综合练习项目：FastAPI 工单 API、PostgreSQL 持久化、政策 RAG（Chroma + BGE + DeepSeek）、MCP 工具服务、LangGraph Agent，以及配套 pytest 测试。

## 功能模块

| 模块 | 说明 |
| --- | --- |
| 工单业务 | `create_ticket.py` / `query_ticket.py` / `append_fault.py` / `ticket_operations.py`：建单、查询、追加故障；幂等键、设备归属校验、工单状态机、事务封装 |
| 设备查询 | `query_devices.py`：按员工身份查询名下设备，区分"设备不存在"与"无权操作" |
| HTTP API | `api.py`：FastAPI 服务，统一把业务异常映射为 404/403/409/422/503，Swagger 文档在 `/docs` |
| 政策 RAG | `policy_documents.py`（按条款切分）→ `policy_index.py`（入库）→ `policy_retrieval.py`（向量召回）→ `policy_reranking.py`（CrossEncoder 重排）→ `policy_qa.py`（带证据生成） |
| MCP 服务 | `mcp_policy_server.py` 以 stdio 暴露 `ask_policy`、`get_ticket_status`、`list_my_devices` 等工具；`mcp_policy_client.py` 负责连接与只读工具白名单 |
| Agent | `policy_agent.py`、`policy_graph.py`、`policy_draft_graph.py`：基于 LangGraph 的工具调用与工单草稿图 |
| 可观测性 | `model_observability.py`：trace_id 透传与模型调用观测 |
| 测试与评估 | `tests/`（幂等、重启恢复、草稿图、可观测性、检索评估）、`run_evaluation.py` |

## 目录结构

```
├── api.py                  # FastAPI 入口
├── create_ticket.py        # 创建维修工单
├── query_ticket.py         # 查询工单
├── append_fault.py         # 追加故障描述
├── query_devices.py        # 查询名下设备
├── ticket_operations.py    # 工单事务与公共校验
├── policy_*.py             # 政策 RAG 与 Agent 各环节
├── mcp_policy_server.py    # MCP 服务端（stdio）
├── mcp_policy_client.py    # MCP 客户端
├── model_observability.py  # trace_id 与调用观测
├── run_evaluation.py      # 政策问答评估脚本
├── docs/                   # 政策语料（借用 / 归还 / 报修规则）
├── sql/                    # 建表脚本（带注释完整版与 .sql 精简版）
├── data/                   # 运行期生成：SQLite、Chroma 向量库（不入库）
└── tests/                  # pytest 测试与评估数据
```

## 环境准备

1. Python 3.11，本地已安装 PostgreSQL。
2. 安装依赖：

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

3. 复制环境变量模板并填写：

```bash
copy .env.example .env         # macOS / Linux: cp .env.example .env
```

`.env` 包含数据库连接、DeepSeek Key、API 地址与 MCP 令牌，已被 `.gitignore` 忽略，不会提交。

## 数据库初始化

按编号顺序执行 `sql/` 下的建表脚本（带注释完整版与 `.sql` 精简版二选一）：

```bash
psql "$DATABASE_URL" -f sql/001_create_repair_tickets.sql
psql "$DATABASE_URL" -f sql/002_create_devices.sql
psql "$DATABASE_URL" -f sql/003_add_pending_unique_index.sql
psql "$DATABASE_URL" -f sql/004_create_repair_ticket_faults.sql
psql "$DATABASE_URL" -f sql/005_create_repair_requests.sql
```

## 运行

### 1. 政策向量索引（首次需要）

```bash
python policy_index.py
```

读取 `docs/*.md`，切块编码后写入 `data/policy_chroma/`。

### 2. 启动 API 服务

```bash
uvicorn api:app --reload
```

- 交互式文档：http://127.0.0.1:8000/docs
- 本地开发替身 Token：`dev-token-u001`（U001）、`dev-token-u002`（U002），仅用于练习，**生产环境必须替换为真实鉴权**。
- 主要接口：`POST /tickets`、`GET /tickets/{ticket_id}`、`POST /tickets/{ticket_id}/faults`、`GET /tickets/{ticket_id}/faults`、`GET /devices/me`、`POST /policy/qa`。

### 3. MCP 服务与 Agent

```bash
python mcp_policy_server.py     # stdio MCP 服务端
python policy_agent.py         # 交互式 Agent（经 MCP 调用工具）
python policy_graph.py         # LangGraph 版政策/工单 Agent
python policy_draft_graph.py   # 工单草稿图（人工确认后再落库）
```

### 4. 评估与测试

```bash
python run_evaluation.py
pytest
```

部分工单测试依赖可用的 PostgreSQL 测试库；纯检索与图结构测试不依赖数据库。

### 扩展政策问答评测

新增 40 道分类型问答题，保留 10 道历史回归题和独立的 6 道试跑题。扩展集的 30 道证据题中，重排后 Top-2 全部命中 27 道，端到端严格通过 32/40。题集、判分口径、逐题输出和复跑命令见 [政策问答扩展评测](reports/policy_qa_extended/README.md)。

## 参考

- FastAPI：https://fastapi.tiangolo.com/
- psycopg2：https://www.psycopg.org/docs/
- LangGraph：https://langchain-ai.github.io/langgraph/
- MCP Python SDK：https://github.com/modelcontextprotocol/python-sdk
- Chroma：https://docs.trychroma.com/
- Sentence-Transformers：https://www.sbert.net/
- DeepSeek API：https://api-docs.deepseek.com/
