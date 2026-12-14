# 设备服务台网页

React + TypeScript + Vite。`src/pages/Desk.tsx` 根据登录角色显示员工或维修员入口。`AgentChat` 恢复会话、发送消息并处理重试，`ApprovalCard` 确认或取消草稿，`DeskRecords` 展示设备、工单和故障记录。

在项目根目录按照[主文档](../README.md)启动 FastAPI 和 PostgreSQL，或者直接使用 Docker Compose。单独调试网页时，在 `web` 目录执行以下命令。

```powershell
npm ci
npm run dev
```

开发环境由 `vite.config.ts` 将 `/api` 请求代理到 `127.0.0.1:8001`。部署时由 Nginx 转发到 API 容器。前端不需要 DeepSeek 密钥。

```powershell
npm run lint
npm run build
```

验证时分别用员工和维修员账号登录，检查刷新恢复、旧确认卡片返回 409 后刷新、登录过期清理以及两个账号的历史隔离。
