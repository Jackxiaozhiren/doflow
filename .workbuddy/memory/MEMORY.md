# DoFlow 项目长期记忆

## 命名与运行时契约（最高优先级，用户明确定义，不可回退）

官方品牌名 **DoFlow**。禁止在任何代码、配置、CLI 帮助信息、论文模板、文档中残留 `CausalDesk` / `causaldesk` 占位名。

| 维度 | 约定值 |
| --- | --- |
| 品牌名 | DoFlow |
| 仓库根 / PyPI 包名 | `doflow` |
| Python 导入包路径 | `src/doflow/` |
| CLI 入口 | `doflow`（`doflow serve` / `doflow analyze` / `doflow bench`） |
| 前端包名 | `doflow-web` |
| 后端环境变量前缀 | `DOFLOW_*` |
| 已定后端环境变量 | `DOFLOW_LLM_PROVIDER`、`DOFLOW_LLM_MODEL`、`DOFLOW_API_KEY`、`DOFLOW_OLLAMA_HOST`、`DOFLOW_PORT=8001` |
| 前端静态沙箱环境变量 | `VITE_DEMO_MODE=static` |
| 后端端口 | `8001` |
| 前端 Vite 端口 | `5174`（必须与 8000/5173 错开，支持双项目并行本地运行） |
| 静态沙箱目标 URL | `https://doflow-sandbox.pages.dev` |

### 落地要点
- 端口硬性错开：后端 8001、前端 5174；不得占用 8000 / 5173。
- 环境变量读取统一走 `DOFLOW_` 前缀；前端仅暴露 `VITE_` 前缀变量。
- CLI 帮助文本、`pyproject.toml` 的 `[project] name`、`scripts` 入口、前端 `package.json` name 均须为新名。
- 任何新增文件/模板/文档落笔前先自检：全文检索 `CausalDesk`、`causaldesk` 应为零命中（大小写不敏感）。
- 审计时排除 `.workbuddy/`：本记忆文件保留旧名仅作检索锚点，不属代码/配置/文档交付物。

## 当前状态
- 2026-12-06：**Phase 0 已完成并通过全部门禁**（32 测试 / 100% 覆盖率 / ruff / mypy strict / tsc / eslint / build）。
- 已交付：`src/doflow/dgp/synthetic.py`（5 类解析真值 DGP）、`src/doflow/dgp/scenarios.py`（5 大商业场景）、`cli.py`（入口 + `scenarios` 子命令）、`frontend/`（doflow-web 工程壳）、CI 双工作流、ADR 0001/0002。
- 关键技术结论：NumPy 2.4.6 + pandas 3.1.2 + Python 3.11 下 causal-learn 0.1.4.8 / DoWhy 0.14 / EconML 0.17.1 全部真实跑通，不需要降级。
- 取舍：前端 TypeScript 固定 5.9.3（typescript-eslint peer `<6.1` 不支持模板默认的 TS 7.0.2）。
- 下一步：等待用户验收 Phase 0，通过后进入 Phase 1（混合因果发现）。
