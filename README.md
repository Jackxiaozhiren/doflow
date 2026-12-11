# DoFlow

[![CI](https://github.com/doflow-org/doflow/actions/workflows/ci.yml/badge.svg)](https://github.com/doflow-org/doflow/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-green.svg)](pyproject.toml)

**本地优先的 AI 因果推演与 What-If 商业决策工作台。** 所有估计、反驳与敏感性计算在本机完成；
不调用付费云资源，静态沙盒零后端运行。

> **在线静态沙盒**：[https://doflow-sandbox.pages.dev](https://doflow-sandbox.pages.dev)
>
> 当前版本已完成 Phase 0–5：真值 DGP、混合因果发现、识别/估计/反驳、五场景快照、
> FastAPI + CLI、React 交互画布 / What-If 工作台、学术基准与可发布 wheel。

---

## Why DoFlow

1. **数学正确性优先。** ATE、置信区间、CATE 与 Cinelli–Hazlett 敏感性值全部由真实估计引擎
   计算；What-If 曲线逐点调用 fitted estimator 的 `effect_inference`，没有插值或手写演示公式。
2. **真值驱动开发。** 每个引擎模块上线前必须先通过已知结构方程与解析真值的合成数据门禁；
   基准套件包含精确 DAG、ATE 与逐行 CATE。
3. **人机协同且可审计。** PC / GES / DirectLiNGAM / NOTEARS 与带理由的领域先验按
   `user_locked > llm_prior > statistical` 合并；每条边保留 provenance，环路实时拦截。
4. **决策可信度可视化。** 三项反驳门禁 + 精确 $RV_q$ 共同决定 GREEN / YELLOW / RED，
   阈值固定，never tuned to manufacture a green label。
5. **一条命令即用。** wheel 内嵌构建后的 SPA，`pip install doflow && doflow serve` 即可在
   `http://127.0.0.1:8001` 打开完整工作台；静态沙盒使用带 SHA-256 指纹的真实引擎快照。

---

## 60 秒 Quickstart

```bash
# 1) 安装并启动（Python 3.11 / 3.12）
pip install doflow
doflow serve                       # http://127.0.0.1:8001

# 2) 离线分析本地 CSV，导出单文件简报
doflow analyze data.csv \
  --treatment coupon_issued --outcome gross_margin_30d \
  --covariates coupon_amount,orders_30d \
  --doses 0,1 --report brief.html

# 3) 学术基准一键复现（离线、零外网依赖）
doflow bench --mode offline
```

源码开发模式：

```bash
uv sync
uv run pytest --cov=doflow --cov-report=term-missing
uv run doflow serve                # 后端 8001

cd frontend
npm ci
npm run dev                        # 前端 5174，代理 /api 到 8001
npm run build:static               # VITE_DEMO_MODE=static 零后端沙盒
```

端口约定：后端 **8001**，Vite **5174**，刻意避开常见的 8000 / 5173，支持双项目并行开发。

---

## 体验入口

| 入口 | 地址 / 命令 | 说明 |
| --- | --- | --- |
| 静态沙盒 | <https://doflow-sandbox.pages.dev> | 纯前端 + 真实快照，含 SHA-256 溯源弹窗 |
| 本地全栈 | `doflow serve` → <http://127.0.0.1:8001> | wheel 内嵌 SPA，支持 CSV 上传与重算 |
| 开发前端 | `npm run dev` → <http://localhost:5174> | Vite 开发模式，CORS 已配置 |
| 命令行分析 | `doflow analyze ... --report brief.md` | Markdown / 零外链 HTML 决策简报 |

五个内置场景：定价弹性（内部最优利润价 1.636）、营销预算（边际报酬递减）、
优惠券 Uplift（高响应 +15.88 / 勿扰分群 −2.56）、SaaS 留存（YELLOW 稳健性告警）、
区域政策（面板 DiD ATT 主口径、25 区域置换检验 p=0.0400）。

---

## 架构总览

```
CSV / 内置场景 ──▶ DGP 真值基座 ──▶ 混合发现（PC/GES/LiNGAM/NOTEARS + 可审计先验）
                                        │  provenance + DAG guard
                                        ▼
                             DoWhy 后门识别 ──▶ EconML DML / Forest / DR-Learner
                                        │
                                        ▼
                       三项反驳门禁 + Cinelli–Hazlett RV_q / 二维 OVB 网格
                                        │
                        ┌───────────────┴───────────────┐
                        ▼                               ▼
              FastAPI (:8001) + CLI              React 交互工作台
              /api/discover … /report            XYFlow 画布 + ECharts 面板
                        │                               │
                        └──── 静态快照（SHA-256） ───────┘
```

核心目录：

- `src/doflow/dgp/`：解析真值结构方程与五大商业场景
- `src/doflow/discovery/`：四种发现算法、先验 Schema、混合合并与 DAG 指标
- `src/doflow/inference/`：识别、EconML 估计、剂量网格、DiD 与合成控制
- `src/doflow/refutation/`：三项反驳、精确 RV_q 与红绿灯评级
- `src/doflow/server/`、`src/doflow/cli.py`：REST 与 CLI
- `frontend/src/`、`frontend/src/sandbox_data/`：工作台与离线快照
- `benchmarks/`、`paper/`：确定性论文基准与 arXiv 骨架
- `docs/adr/`：架构决策记录

---

## 学术基准与论文

```bash
# 离线：真实跑 PC / GES / DirectLiNGAM / NOTEARS（含 standardize 消融）、
#       Hybrid 与 LinearDML / CausalForestDML / DRLearner
uv run doflow bench --mode offline
# → benchmarks/results/results.json、summary.md
# → paper/tables/{discovery,estimation,ablation,llm}.tex

# 多 LLM：逐条 JSONL 实时落盘 + --resume 断点续传
DOFLOW_LLM_PROVIDER=openai DOFLOW_API_KEY=... \
uv run doflow bench --mode llm \
  --models openai:gpt-4o-mini,anthropic:claude-3-5-haiku \
  --resume
```

离线模式绝不填写未执行模型的分数；`llm.tex` 明确标注 `Not executed (offline mode)`。
论文骨架 `paper/main.tex` 通过 `\input{tables/...}` 引用自动生成表格，公式与代码实现一致。

引用格式：

```bibtex
@software{doflow2026,
  title  = {DoFlow: Auditable Human--AI Causal Discovery and What-If Decision Sandboxes},
  author = {DoFlow Contributors},
  year   = {2026},
  url    = {https://github.com/doflow-org/doflow}
}
```

---

## 质量门禁（本机实测）

| 项目 | 命令 | 结果 |
| --- | --- | --- |
| Python 风格 / 类型 | `ruff check .` / `ruff format --check .` / `mypy --strict src` | 全绿，51 文件，`src/` 下 `# type: ignore` 0 命中 |
| 真值数学 | `uv run pytest --cov=doflow --cov-report=term-missing` | 120 passed，覆盖率 90% |
| 离线基准 | `uv run doflow bench --mode offline` | 生成真实 JSON / Markdown / 4 张 LaTeX 表 |
| Wheel | `uv build` + 隔离 venv 安装 | CLI / SPA / bench 冒烟全绿 |
| 前端 | `npx tsc --noEmit`、`npm run lint`、`npm test`、`npm run build`、`npm run build:static`、`npm run test:e2e` | 全绿；ECharts 按需导入后 JS gzip 376.17 kB |
| 命名守卫 | 全仓检索 | 旧占位名与开发阶段标记 0 命中 |

## 许可证与文档

Apache-2.0。架构决策见 [`docs/adr/`](docs/adr/)；CI 与静态部署配置见
[`.github/workflows/`](.github/workflows/)。
