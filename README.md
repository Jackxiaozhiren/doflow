# DoFlow

开源本地 AI 因果推演与 What-If 商业决策沙盒。所有计算在本机执行，零付费云资源依赖。

> 当前处于 **Phase 4**：工程脚手架、真值 DGP、混合因果发现、识别/估计/反驳引擎、
> 五场景离线快照、FastAPI 服务、CLI 业务闭环与 React 因果画布 / What-If 工作台
> 已完成并通过门禁；Phase 5（学术基准与开源发布打磨）尚未交付。
> 本 README 只描述已真实存在的能力。

## 设计原则

1. **数学正确性优先**：所有效应量、置信区间、CATE 与敏感性指标由后端真实估计引擎计算，不使用插值或演示公式。
2. **真值驱动开发**：每个因果引擎模块上线前，必须先有已知结构方程与解析真值的合成数据基准。
3. **离线可用**：统计发现、识别、估算、反驳全链路在无 LLM、无网络环境下完整可运行。

## 快速开始

```bash
# 后端环境（Python 3.11，uv 管理）
uv sync
uv run pytest -q                      # 真值校验
uv run ruff check . && uv run ruff format --check .
uv run mypy --strict src
```

```bash
# 前端（Node 20+，端口 5174，与 8000/5173 错开以支持双项目并行）
cd frontend
npm install
npm run dev        # http://localhost:5174
npm run build
```

> Vite 默认绑定 `localhost`（本机解析为 IPv6 `::1`）。浏览器请使用 `localhost:5174`；
> 若脚本按 IPv4 探测，请改用真实回环地址或显式设置 `server.host`。`strictPort` 生效，
> 5174 被占用时启动会直接失败而不是换端口。

后端服务端口固定为 `8001`，前端 Vite 端口固定为 `5174`。静态沙盒通过 `VITE_DEMO_MODE=static`
切换为零后端模式，部署目标 `https://doflow-sandbox.pages.dev`。

## 环境变量

| 变量 | 说明 |
| --- | --- |
| `DOFLOW_PORT` | 后端监听端口，默认 `8001` |
| `DOFLOW_LLM_PROVIDER` | `ollama` / `openai` / `anthropic` / `gemini` / `none`（纯统计离线） |
| `DOFLOW_LLM_MODEL` | 模型标识 |
| `DOFLOW_API_KEY` | BYOK 密钥（本地 Ollama 不需要） |
| `DOFLOW_OLLAMA_HOST` | 默认 `http://localhost:11434` |
| `VITE_DEMO_MODE` | 设为 `static` 时前端读取预计算快照 |

## 质量门禁（本机实测，2026-12-10，含 Phase 4）

| 门禁 | 命令 | 结果 |
| --- | --- | --- |
| 依赖锁定 | `uv lock` / `uv sync` | 依赖已锁定，含 `httpx`（LLM 适配器） |
| Lint | `ruff check .` | All checks passed |
| 格式 | `ruff format --check .` | 全部文件已格式化 |
| 类型 | `mypy --strict src` | Success: no issues found in 24 source files；`src/` 下 `# type: ignore` **0 命中** |
| 真值数学 | `uv run pytest --cov=doflow --cov-report=term-missing` | 113 passed，语句/分支覆盖率 **91%** |
| 前端类型 | `npx tsc --noEmit`（strict + noUncheckedIndexedAccess） | 通过 |
| 前端 Lint | `npm run lint`（eslint + typescript-eslint type-checked） | 通过 |
| 前端构建 | `npm run build` / `npm run build:static` | 1,647.88 kB JS（gzip 547.92 kB）/ 28.81 kB CSS |
| 前端单测 / E2E | `npm test` / `npm run test:e2e` | 3 passed / 5 passed，0 console.error 与 0 pageerror |
| 开发服务器 | `npm run dev` → `http://localhost:5174` | HTTP 200，端口独享（`strictPort`） |

已实测的运行环境：Python 3.11.15 · NumPy 2.4.6 · pandas 3.1.2 · SciPy 1.15.3 ·
scikit-learn 1.9.1 · statsmodels 0.15.0 · LightGBM 4.7.0 · DoWhy 0.14 · EconML 0.17.1 ·
causal-learn 0.1.4.8 · DuckDB 2.0.1 · FastAPI 0.165.2 · Pydantic 2.14.4 · Typer 0.29.3 ·
Node 22 · Vite 8.4.1 · React 19.3.1。

`PC`、`DoWhy` 后门线性估计、`EconML.LinearDML` 三者均已在上述版本矩阵上真实跑通
（合成线性混淆数据上估计值 2.076 / 2.061，真值 2.0），无需降级 NumPy 或 pandas。

### 一项显式取舍：TypeScript 版本

前端初始模板给出 TypeScript 7.0.2，但 `typescript-eslint` 的 peer 范围是 `<6.1`。为满足
「eslint 门禁必须可用」的硬要求，项目固定 TypeScript 5.9.3；待 typescript-eslint 支持 7.x
后再升级，届时仅需改动 `frontend/package.json` 一行。

## Phase 1 验收结果（真实 SHD / F1，n=4000，seed=7）

| 数据 | 算法 | 骨架 SHD | 有向结构 F1 | 输出无环 |
| --- | --- | --- | --- | --- |
| 高斯线性 4 节点 | PC | 1 | 0.500 | 是 |
| 高斯线性 4 节点 | GES | 1 | 0.500 | 是 |
| 高斯线性 4 节点 | DirectLiNGAM | 1 | 0.667 | 是 |
| 高斯线性 4 节点 | NOTEARS | 1 | 0.909 | 是 |
| 非高斯 4 节点 DAG | PC | 0 | 0.000（CPDAG 未定向） | 是 |
| 非高斯 4 节点 DAG | GES | 0 | 0.667 | 是 |
| 非高斯 4 节点 DAG | DirectLiNGAM | **0** | **1.000** | 是 |
| 非高斯 4 节点 DAG | NOTEARS | 2 | 0.500 | 是 |

DirectLiNGAM 的高斯数据结果不作结构恢复声称：高斯噪声下其顺序不可识别。NOTEARS 曾测试
纯罚函数版本（SHD 0，但阈值化输出**有环**）；按「DAG 正确性优先」选择增广拉格朗日版本，
如实保留 SHD=2 的代价，详见 `docs/adr/0003`。

先验注入验证（真实发现结果 + 模拟小样本漏边）：骨架 SHD **1 → 0**，新增边
`x0 → x2` 的 provenance 为 `llm_prior`。人工锁定边成环时抛 `CycleError`，统计边成环时
按 `would_create_cycle` 原因丢弃；`has_cycle` 为 Kahn 拓扑排序，O(V+E)。

结构恢复指标位于 `discovery/metrics.py`：`skeleton_shd`（忽略方向）、`directed_shd`
（加边 / 删边 / 反转边各计 1）、`structural_f1`，Phase 5 论文基准直接复用。PC/GES 的
CPDAG 未定向边保留在 `DiscoveryResult.undirected_edges` 与 `HybridGraph.undirected_edges`，
可由 `temporal_tiers`、人工锁定边定向；未能定向的边仍显式暴露给前端提示用户，只有已定向
无环边进入下游 DoWhy。NOTEARS 的 `standardize: bool = True` 可显式关闭（量纲权衡见 ADR 0003）。

## Phase 2 数学验收（真实终端输出）

| 指标 | 数值 |
| --- | --- |
| ATE 偏差（12 个 seed，n=1500） | 平均 `-0.0063`，最大绝对误差 `0.0564` |
| 95% CI 覆盖率 | **12/12** |
| 非线性异质 DGP（CausalForestDML） | ATE `1.4485`（真值 `1.4772`），PEHE `0.2956`，CATE 相关 `0.9674` |
| DiD 事件研究（n=120 区域 × 8 期） | ATT `2.4269`（真值 `2.5`，误差 `0.0731`），平行趋势 p=`0.8624` |
| 合成控制（12 供体） | 效应 `3.0350`（真值 `3.0`，误差 `0.0350`），pre-RMSPE `0.0112`，置换 p=`0.0769` |
| Cinelli-Hazlett 不动点 | `R²_dz=0.6374 ⇒ R²_yz=0.6374`，调整后估计 ≈0 |
| 遮蔽型隐藏混淆 | RV_q `0.6374 → 0.1174`，RV_q,0.05 `0.6186 → 0.0659`，评级 **GREEN → YELLOW** |
| What-If 剂量网格（来自 estimator） | 剂量 0.5/1.0/1.5 → 效应 `1.0179/2.0358/3.0537`，区间逐点来自 `effect_inference` |

`inference/` 提供 DoWhy 最小后门识别、LinearDML/CausalForestDML/DRLearner、
事件研究 DiD、凸权重合成控制与真实预测驱动的剂量-响应网格；
`refutation/` 提供三项重拟合反驳门禁、精确 Cinelli-Hazlett RV 与二维等高线、红绿灯评级。
数学口径与已否决的假精度做法见 `docs/adr/0004`。

## Phase 3 交付物与快照实测

- `scripts/build_sandbox_snapshots.py`：真实调用发现/识别/估计/反驳/敏感性/面板引擎，导出
  `frontend/src/sandbox_data/{pricing,marketing,coupon,retention,policy}.json` 与 `manifest.json`。
  manifest 记录数据 SHA-256、引擎版本、运行耗时与一键复现命令；幂等性与指纹校验由测试锁定。
- `src/doflow/server/app.py`：FastAPI 全链路 REST（默认 `DOFLOW_PORT=8001`），支持 CSV 上传、
  场景载入、发现（含 `undirected_edges`）、边编辑/锁定与防环重算、识别+估计+反驳+敏感性、
  实时 What-If、Markdown/离线 HTML 简报导出。
- `doflow serve` / `doflow analyze <csv>` / `doflow bench` 入口；简报为单文件 HTML，零 CDN、零外链。

| 场景 | 真实估计效应 | 评级 | 关键结果 |
| --- | --- | --- | --- |
| 定价弹性 | ATE `-1.5227` | GREEN | 内部利润最优价 `1.636`，曲线来自真实剂量网格 |
| 营销预算 | ATE `+6.4200` | GREEN | 边际报酬递减 `True` |
| 优惠券 Uplift | ATE `+8.5305` | GREEN | 高响应 `+15.88` / 负效应分群 `−2.56` |
| SaaS 留存 | ATE `+0.1036` | YELLOW | 含全部 4 门禁与敏感性等高线 |
| 区域政策 | ATE `+1.8565` | GREEN | 1 处理 + 24 对照，DiD ATT `4.1289`，合成控制 p=`0.0400` |

## Phase 4 交互工作台

`CausalCanvas.tsx` 基于 `@xyflow/react`：四种边状态（实线 statistical、虚线 llm_prior 悬浮显示
rationale、加粗 LOCK 的 user_locked、无箭头点线的 undirected），支持拖拽、点击边锁定 /
反转 / 删除、无箭头边快速定向、新增连线与「Unobserved Confounder」节点；前端 Kahn
防环即时拦截，本地后端模式同步走 `/api/graph/edit` 重算。

`WhatIfPanel.tsx` 按场景形态自适应：连续干预页提供滑块、KPI 与 ECharts 剂量-响应 + 置信带
（定价标注内部最优价 1.636，营销呈现边际递减）；离散 Uplift 页展示 ATE 与分群 CATE，并
支持定向阈值模拟净收益；政策页展示 DiD 事件研究、平行趋势与合成控制轨迹，主展示口径为
面板 DiD ATT / 合成控制效应，横截面 ATE 仅为链路参考（`policy.primary_estimate` 快照字段
已显式声明口径差异）。

`RefutationPanel.tsx` 展示 GREEN/YELLOW/RED 徽章、三项反驳状态卡片与 Cinelli-Hazlett
真实 OVB 二维网格热力图 / RV 阈值；Markdown 与单文件离线 HTML 简报在静态沙盒与后端模式
均可下载。`VITE_DEMO_MODE=static` 零后端运行，SHA-256 溯源弹窗显示数据指纹与复现命令；
后端模式支持 CSV 上传、非阻塞进度提示与错误边界。FastAPI 已为 Vite `5174` 配置 CORS，
并在 `frontend/dist` 存在时由 `doflow serve`（8001）直接托管单页应用。

## 合成真值 DGP（Phase 0 交付物）

`src/doflow/dgp/synthetic.py` 提供 5 类携带解析真值的生成器，全部可复现（固定 seed，
流式 NumPy `Generator`，不污染全局随机状态）：

| 生成器 | 结构 | 已知真值 |
| --- | --- | --- |
| `linear_confounded` | `U → T, U → Y, T → Y` | 解析 ATE = 结构系数 |
| `nonlinear_heterogeneous` | 非线性基函数 + 可加异质效应 `τ(x)` | ATE = `E[τ(X)]`，逐样本 CATE |
| `hidden_confounding` | 未观测 `U` 同时驱动 `T` 与 `Y` | 观测调整集得到的偏差方向与幅度已知 |
| `panel_did` | 两期/多期面板，平行趋势成立 | 真实 ATT |
| `synthetic_control` | 处理单元 = 供体单元凸组合 + 冲击 | 真实处理效应、真实权重 |

`src/doflow/dgp/scenarios.py` 在其上构建 5 个商业场景（动态定价、营销预算分配、
优惠券 Uplift、SaaS 留存干预、区域政策评估），字段名与业务语义对齐，供后续引擎与沙盒复用。

## 目录

```
src/doflow/          后端与因果引擎（src 布局）
  dgp/               合成真值数据生成器与商业场景
  discovery/         混合因果发现（Phase 1）
  inference/         识别、DML/CausalForest、面板（Phase 2）
  refutation/        反驳门禁与敏感性分析（Phase 2）
  llm/               Ollama 与 BYOK 统一适配（Phase 1）
  server/            FastAPI（Phase 3）
frontend/            doflow-web（React 19 + Vite + TS strict）
tests/               unit / integration / causal_truth
benchmarks/          SHD、PEHE、CI 覆盖率等评测（Phase 5）
paper/               arXiv 技术报告骨架（Phase 5）
```

## 许可

Apache-2.0
