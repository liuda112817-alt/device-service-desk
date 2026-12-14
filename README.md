# 设备服务台（device-service-desk）

员工可以通过网页查询设备和政策，确认报修或补充故障。维修员接单并提交维修结果，员工验收通过后关闭工单，也可以填写原因退回。LangGraph 保存对话和待确认草稿，FastAPI 通过 PostgreSQL 保证账号、角色权限及工单状态一致。

## Docker Compose 部署

在项目根目录复制部署模板，再填写 `POSTGRES_PASSWORD` 和 `DEEPSEEK_API_KEY`。使用随机的字母数字密码即可沿用模板中的 `DATABASE_URL`，它会引用同一文件中的数据库配置。

```powershell
Copy-Item .env.deploy.example .env.deploy
docker compose --env-file .env.deploy config --quiet
docker compose --env-file .env.deploy up -d --build --wait
docker compose --env-file .env.deploy ps
```

- [设备服务台](http://127.0.0.1:8080) 和 [FastAPI 文档](http://127.0.0.1:8080/api/docs) 共用 Nginx 入口。Nginx 提供静态网页，将 `/api/...` 转发到 Compose 网络里的 `api:8001`。PostgreSQL 在同一网络中的地址是 `db:5432`。
- 默认只在本机监听。开放给其他用户时，在受控的入口配置 HTTPS，再按部署环境调整 `WEB_BIND_ADDRESS` 和 `WEB_PORT`。
- 空的 PostgreSQL 数据卷会执行 `sql/001` 到 `008` 的初始化脚本。已有数据卷升级时需显式执行新增迁移。修改环境变量中的数据库密码后，已有数据库角色的密码也要同步修改。
- `pg_data` 保存账号、Token 会话、设备与工单。`app_data` 保存 `agent_checkpoints.sqlite` 和 `policy_chroma/`。`model_cache` 保存 Hugging Face 模型缓存。重建容器或执行普通 `docker compose down` 会保留这些卷。`down -v` 会删除它们。
- API 使用一个 Uvicorn 进程。Agent 的会话锁保存在该进程内，SQLite 检查点通过本机命名卷持久化。

### 初始化账号和政策索引

```powershell
docker compose --env-file .env.deploy exec api python -m scripts.create_invitation --username employee_demo --role employee
docker compose --env-file .env.deploy exec api python -m scripts.create_invitation --username technician_demo --role technician
```

在网页的「使用邀请码激活」设置密码。员工账号激活后，再分配一台设备。

```powershell
docker compose --env-file .env.deploy exec api python -m scripts.add_device --username employee_demo --device-id DEMO-001 --device-name 办公显示器
docker compose --env-file .env.deploy exec api python -m service_desk.rag.policy_index
docker compose --env-file .env.deploy exec api python -c "from service_desk.rag.policy_reranking import get_reranker_model; get_reranker_model()"
```

首次建索引和准备重排模型需要下载 BGE 模型。两个模型都进入缓存卷后，可将 `HF_HUB_OFFLINE` 设为 `1` 并重建 API。政策回答和 Agent 对话仍需连接 DeepSeek。

### 部署验收

1. 分别用员工和维修员登录，在 `/desk` 刷新，确认回到对应工作台。员工能查看自己的设备和报修，维修员能看到待接单池和自己接手的工单。
2. 员工用对话创建报修，到待确认卡片时刷新页面，应能恢复草稿。确认后维修员在对话里接单、提交维修结果。员工可先退回，待维修员再次提交后再验收通过。
3. 政策问答试问「备用投影仪最多能借多久？」核对回答和来源条款。
4. 在另一条草稿待确认时，运行以下命令。刷新工作台后核对原草稿、历史消息及已存在的工单，继续确认或取消。用新账号检查会话隔离。

```powershell
docker compose --env-file .env.deploy up -d --force-recreate --wait db api web
docker compose --env-file .env.deploy logs --tail 100 api web db
```

## 功能模块

| 模块 | 说明 |
| --- | --- |
| 工单业务 | `service_desk/repairs/`：创建、补充故障、接单、提交维修结果、验收通过或退回，以及幂等、归属校验和事务 |
| 设备查询 | `query_devices.py`：按员工身份查询名下设备，区分"设备不存在"与"无权操作" |
| HTTP API | `api.py`：FastAPI 服务，统一把业务异常映射为 404/403/409/422/503，Swagger 文档在 `/docs` |
| 政策 RAG | `policy_documents.py`（按条款切分）→ `policy_index.py`（入库）→ `policy_retrieval.py`（向量召回）→ `policy_reranking.py`（CrossEncoder 重排）→ `policy_qa.py`（带证据生成） |
| MCP 服务 | `mcp_policy_server.py` 以 stdio 暴露 `ask_policy`、`get_ticket_status`、`list_my_devices` 等工具；`mcp_policy_client.py` 负责连接与只读工具白名单 |
| Agent | `service_desk/workflows/service_desk_graph.py`：角色路由、只读工具、草稿确认与提交恢复 |
| 网页 | `web/`：账号激活、员工与维修员工作台、对话、待确认草稿及工单列表 |
| 可观测性 | `model_observability.py`：trace_id 透传与模型调用观测 |
| 测试与评估 | `tests/`（幂等、重启恢复、草稿图、可观测性、检索评估）、`run_evaluation.py` |

## 目录结构

```
├── service_desk/           # FastAPI、工单与鉴权、Agent、MCP、RAG
├── web/                    # React 网页与 Nginx 配置
├── scripts/                # 管理脚本
├── compose.yaml            # PostgreSQL、API 与网页服务
├── docs/                   # 政策文档
├── sql/                    # PostgreSQL 初始化脚本
├── data/                   # 本地开发的 SQLite 检查点与 Chroma 索引
├── evaluations/            # 政策评测
└── tests/                  # pytest 回归用例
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

`.env` 用于配置数据库连接、DeepSeek Key 和 FastAPI 服务地址，会话 Token 由登录接口签发。

## 数据库初始化

按编号顺序执行 `sql/` 下的建表脚本。

```bash
psql "$DATABASE_URL" -f sql/001_create_repair_tickets.sql
psql "$DATABASE_URL" -f sql/002_create_devices.sql
psql "$DATABASE_URL" -f sql/003_add_pending_unique_index.sql
psql "$DATABASE_URL" -f sql/004_create_repair_ticket_faults.sql
psql "$DATABASE_URL" -f sql/005_create_repair_requests.sql
psql "$DATABASE_URL" -f sql/006_create_auth_tables.sql
psql "$DATABASE_URL" -f sql/007_create_invitations.sql
psql "$DATABASE_URL" -f sql/008_expand_ticket_lifecycle.sql
```

## 运行

### 1. 政策向量索引（首次需要）

```bash
python -m service_desk.rag.policy_index
```

读取 `docs/*.md`，切块编码后写入 `data/policy_chroma/`。

### 2. 启动 API 服务

```bash
python -m uvicorn service_desk.api:app --reload --port 8001
```

- 交互式文档：http://127.0.0.1:8001/docs
- 员工用邀请码调用 `POST /auth/activate` 设置密码，再通过 `POST /auth/login` 获取 Bearer Token。`GET /auth/me` 返回服务端确认的员工编号。
- 员工已经激活账号时可以直接登录。管理员可运行 `python -m scripts.create_invitation --username 员工账号` 发放邀请码。
- 业务接口：`POST /tickets`、`GET /tickets/{ticket_id}`、`POST /tickets/{ticket_id}/faults`、`GET /tickets/{ticket_id}/faults`、`GET /devices/me`、`POST /policy/qa`。

### 3. MCP 服务与 Agent

```bash
python -m service_desk.workflows.policy_draft_graph
python -m service_desk.workflows.policy_agent
python -m scripts.policy_graph
```

启动 CLI 后，在终端输入员工账号和密码。CLI 登录成功后再启动 MCP 子进程，将本次登录签发的 Token 交给子进程。MCP 调用 FastAPI 时使用 Bearer 认证。选择「新建」后输入实际故障描述，再从本人设备中选择并确认提交。同一员工重新登录后仍可恢复原报修草稿。

### 4. 评估与测试

```bash
python -m evaluations.run_evaluation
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
