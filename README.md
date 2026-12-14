# 企业 IT 设备智能服务台

做这个项目时，我碰到过一个问题。员工刚报修完显示器，又说了一句“屏幕还闪”。第一版把这句话当成了新报修，数据库拦住了重复工单，助手却让员工一直重试。

现在，遇到这种只描述现象的追问，助手会先问清楚“你想补充刚才的工单，还是新建报修？”如果员工选择补充，服务端在提交时还得再查一次工单状态。万一维修员刚刚接了单，就不能再改他接单时看到的故障清单。

这是一个可以在本地跑起来的个人项目。员工和维修员各有一个工作台。员工在对话里报修、查进度、问政策，维修员从待接单池接单，处理完再把结果交给员工验收。资产和政策按企业 IT 场景模拟。借用、归还和交接只提供规则查询，实际可办理的业务集中在报修。

[运行项目](#docker-compose-部署) · [网页](web/README.md) · [Agent 编排](service_desk/workflows/service_desk_graph.py) · [RAG 实验与逐题记录](reports/rag_v2/README.md)

## 一张工单怎么走

```mermaid
flowchart LR
    A[员工确认报修] --> B[待接单]
    B -->|原报修人补充故障| B
    B -->|维修员接单| C[处理中]
    C -->|提交维修结果| D[待验收]
    D -->|验收退回| C
    D -->|验收通过| E[已关闭]
```

**模型可以决定查什么，写入要等人确认。** [LangGraph 工作流](service_desk/workflows/service_desk_graph.py)按登录角色给模型提供只读工具。员工说“显示器黑屏了”，助手查本人设备，缺编号就让员工选，信息齐了再展示草稿。新建、补充、接单、提交结果、验收和退回都有专门的提交节点。FastAPI 在写入前校验身份、归属和工单状态。

**确认之后断网了怎么办？** 网页端用 SQLite 保存会话、草稿和提交参数。新建或补充时，如果服务器已写入、客户端却没收到回执，重试会带上原来的 `request_id`，服务端核对参数后返回原记录。接单、验收这类操作先查当前状态。旧确认卡片已经过期时，接口返回 409，网页重新拉取会话。对应的[跨进程测试](tests/test_repair_restart.py)和[网页会话测试](tests/test_agent_session_recovery.py)可以单独查看。

**“待验收能不能补充故障”和“我的单子到哪一步了”走两条查询路径。** 前者查[政策条款](docs/报修规则.md)，后者查 PostgreSQL 中本人的工单。浏览器通过 Nginx 访问 [FastAPI](service_desk/api.py)，API 进程内的 Agent 通过 stdio 调用 [MCP 工具](service_desk/mcp_tools/mcp_policy_server.py)，工具携带当前会话凭证调用业务接口。政策问答用同一个 `trace_id` 关联检索、重排和模型日志。

## 政策问答怎么评

“我想给待接单的工单补充 501 个字符，能发吗？”只搜到《报修规则》第四条，能回答谁可以补充，却不知道字数上限。还得查到第二条，才有依据告诉员工最多写 500 个字符。评测里把这类题的必要条款都列出来，少一条就不算找齐。

知识库有 7 份制度、70 个条款。用 60 道开发题比较 6 种检索方案，选好方案后在单独保留的 30 道题上用同一模型作答，另留 40 道回归题检查旧场景。

| 同一套验收题 | 向量取 3 条，重排留 2 条 | 混合召回取 8 条，重排留 3 条 |
|---|---:|---:|
| 找齐全部必要条款 | 13/25 | 16/25 |
| 其中，需多条依据的问题 | 6/17 | 9/17 |
| 回答通过要点与引用检查 | 18/30 | 22/30 |
| 检索及构建提示词的中位耗时（本机预热后） | 246 ms | 650 ms |

新版用 BGE 和 BM25 分别查找条款，RRF 合并排名，再由 CrossEncoder 重排。**这次多答对 4 题，检索中位耗时也增加了约 404 毫秒。** 对照中同时改了候选数和交给模型的条款数，无法把收益单独归给某个算法。题目是模拟场景，回答由 DeepSeek 生成，Codex 按预先标注的要点和引用评分。

[实验报告](reports/rag_v2/README.md)里可以看到一道跨周末的计时题为什么答对了，以及一道设备交接题为什么还会漏答。只想核对数字，在仓库根目录用 Python 3.11 运行 `python -m evaluations.verify_report` 即可，无需下载模型或填写密钥。

## Docker Compose 部署

首次部署需要 Docker Compose。先在项目根目录复制模板。已有 `.env.deploy` 的话跳过复制，保留原配置。

```powershell
Copy-Item .env.deploy.example .env.deploy
```

在 `.env.deploy` 中填写 `POSTGRES_PASSWORD` 和 `DEEPSEEK_API_KEY`。使用随机的字母数字密码即可沿用模板中的 `DATABASE_URL`，它会引用同一文件中的数据库配置。

```powershell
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

## 在已有部署更新政策

先修改 `docs/*.md`，保留每个文件唯一的 `#` 标题和不重复的 `##` 条款名。容器内的政策来自 API 镜像。选空闲时段运行一次建库作业，避免读写同一 Chroma 目录。

```powershell
docker compose --env-file .env.deploy build api
docker compose --env-file .env.deploy stop api
docker compose --env-file .env.deploy run --rm --no-deps api python -m service_desk.rag.policy_index
docker compose --env-file .env.deploy up -d --no-deps --wait api web
```

索引作业会覆盖已有条款，校验新内容后清除已删除、改名的旧条款，只管理 `device_policies` 集合。政策变更时，需要同时复核题目、必要证据和评分。已发布的结果仅适用当时的语料版本。

## 不用 Docker 开发

本地使用 Python 3.11 与 PostgreSQL，先创建 `repair_system` 数据库。下面以 PowerShell 为例。保留已有环境文件，只在首次安装时复制模板。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

填写本机数据库连接和模型密钥。以下 SQL 初始化只对空库执行一次，`psql` 按提示输入密码，替换示例账号。

```powershell
Get-ChildItem sql/*.sql | Sort-Object Name | ForEach-Object {
    psql -h 127.0.0.1 -U your_db_user -d repair_system -v ON_ERROR_STOP=1 -f $_.FullName
    if ($LASTEXITCODE -ne 0) { throw "数据库初始化失败" }
}
python -m service_desk.rag.policy_index
python -m uvicorn service_desk.api:app --host 127.0.0.1 --port 8001
```

在另一个终端执行 `python -m scripts.create_invitation --username employee_demo --role employee`，账号激活后用 `python -m scripts.add_device --username employee_demo --device-id DEMO-001 --device-name 办公显示器` 分配设备。前端按[网页说明](web/README.md)启动。可通过 [Swagger UI](http://127.0.0.1:8001/docs) 调试，登录后将 Token 填入 Authorize。CLI 入口为 `python -m service_desk.workflows.service_desk_graph`，该入口使用内存检查点，跨重启恢复请用网页。

## 测试与评测

```powershell
python -m pytest -q tests/test_policy_retrieval_v2.py tests/test_policy_qa_extended.py -o asyncio_default_fixture_loop_scope=function
python -m evaluations.verify_report
```

上面两项不使用付费模型。全量工单测试需要本机已初始化的 `repair_system` 数据库，默认用 `.env` 中的 `DATABASE_URL`，可用 `TEST_DATABASE_URL` 指向本机独立测试库。测试在临时 schema 中执行，所用账号需要创建 schema 的权限。

```powershell
python -m pytest -q -o asyncio_default_fixture_loop_scope=function
npm --prefix web run lint
npm --prefix web run build
```

检索实验使用本地模型，回答回放会产生 DeepSeek API 费用。详细命令见[实验报告](reports/rag_v2/README.md)。最初三份政策的[历史结果](reports/policy_qa_extended/README.md)仅作存档。
