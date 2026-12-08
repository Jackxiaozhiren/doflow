"""DoFlow command line interface: serve, analyze, bench and scenario catalogue."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from doflow import __version__
from doflow.dgp.scenarios import SCENARIO_KEYS, build_scenario
from doflow.inference.estimators import EstimatorMethod, Nuisance, TreatmentFeaturizer
from doflow.refutation.scorecard import render_html, render_markdown
from doflow.server.pipeline import run_analysis

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="DoFlow：本地 AI 因果推演与 What-If 决策沙盒",
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"DoFlow [bold]{__version__}[/bold]")
        raise typer.Exit


VersionOption = Annotated[
    bool,
    typer.Option("--version", "-V", callback=_version_callback, is_eager=True, help="显示版本号"),
]


@app.callback()
def main(
    version: VersionOption = False,  # typer 通过 eager callback 消费该参数
) -> None:
    """DoFlow：本地 AI 因果推演与 What-If 决策沙盒。"""


def _split(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="监听地址")] = "127.0.0.1",
    port: Annotated[int, typer.Option(envvar="DOFLOW_PORT", help="监听端口，默认 8001")] = 8001,
    reload: Annotated[bool, typer.Option(help="开发模式热重载")] = False,
) -> None:
    """启动本地因果推理 API 服务（默认端口遵循 DOFLOW_PORT=8001，环境变量优先级高于默认值）。"""
    actual_port = int(os.getenv("DOFLOW_PORT", str(port)))
    console.print(f"DoFlow API 启动于 http://{host}:{actual_port}")
    uvicorn.run("doflow.server.app:app", host=host, port=actual_port, reload=reload)


@app.command()
def analyze(  # noqa: PLR0917 - Typer 的选项即命令界面，参数数量由 API 决定
    data: Annotated[Path, typer.Argument(help="CSV 路径")],
    treatment: Annotated[str, typer.Option(help="干预列名")],
    outcome: Annotated[str, typer.Option(help="结果列名")],
    covariates: Annotated[str, typer.Option(help="协变量列名，逗号分隔")] = "",
    effect_modifiers: Annotated[str, typer.Option(help="效应修饰因子，逗号分隔")] = "",
    method: Annotated[EstimatorMethod, typer.Option(help="估计量")] = "linear_dml",
    nuisance: Annotated[Nuisance, typer.Option(help=" nuisance 模型")] = "linear",
    treatment_featurizer: Annotated[
        TreatmentFeaturizer, typer.Option(help="连续干预的多项式展开")
    ] = "none",
    doses: Annotated[str, typer.Option(help="What-If 剂量，逗号分隔")] = "",
    baseline_dose: Annotated[float, typer.Option(help="What-If 基准剂量")] = 0.0,
    report: Annotated[Path | None, typer.Option(help="简报输出路径（.md / .html）")] = None,
) -> None:
    """离线运行发现 → 识别 → 估计 → 反驳全链路并导出报告。"""
    if not data.exists():
        raise typer.BadParameter(f"文件不存在：{data}")
    frame = pd.read_csv(data)
    bundle = run_analysis(
        frame,
        treatment=treatment,
        outcome=outcome,
        covariates=_split(covariates),
        effect_modifiers=_split(effect_modifiers),
        method=method,
        nuisance=nuisance,
        treatment_featurizer=treatment_featurizer,
        doses=tuple(float(item) for item in _split(doses)),
        baseline_dose=baseline_dose,
    )
    result = bundle.result
    table = Table(title="DoFlow 分析结果", show_lines=False)
    table.add_column("指标")
    table.add_column("数值", justify="right")
    table.add_row("评级", result["scorecard"]["rating"])
    table.add_row("ATE", f"{result['estimate']['ate']:+.4f}")
    table.add_row(
        "95% CI",
        f"[{result['estimate']['ci_low']:+.4f}, {result['estimate']['ci_high']:+.4f}]",
    )
    table.add_row("RV_q", f"{result['sensitivity']['rv_q']:.4f}")
    table.add_row("RV_q,alpha", f"{result['sensitivity']['rv_q_alpha']:.4f}")
    table.add_row(
        "后门调整集",
        ", ".join(result["identification"]["adjustment_set"]) or "（空）",
    )
    console.print(table)

    if report is not None:
        content = (
            render_html(bundle.brief)
            if report.suffix.lower() in {".html", ".htm"}
            else render_markdown(bundle.brief)
        )
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(content, encoding="utf-8")
        console.print(f"简报已写入 [bold]{report}[/bold]")


@app.command()
def bench(
    algorithms: Annotated[str, typer.Option(help="逗号分隔的算法列表")] = "pc,ges,lingam,notears",
    export: Annotated[str, typer.Option(help="结果导出目录")] = "benchmarks/results",
) -> None:
    """跨算法 / 跨 LLM 基准入口（Phase 5 接入真实评测）。"""
    console.print(
        f"[yellow]bench[/yellow] 入口已保留（algorithms={algorithms}, export={export}）；"
        "真实基准评测将在 Phase 5 接入，当前不输出占位数值。"
    )
    raise typer.Exit(code=2)


@app.command("scenarios")
def list_scenarios(
    seed: Annotated[int, typer.Option(help="随机种子")] = 20261206,
) -> None:
    """列出内置商业场景及其解析真值 ATE。"""
    table = Table(title="DoFlow 内置场景（真值来自结构方程，非估计值）", show_lines=False)
    table.add_column("key", style="cyan")
    table.add_column("场景", style="bold")
    table.add_column("样本量", justify="right")
    table.add_column("真值 ATE", justify="right")
    table.add_column("结果单位")

    for key in SCENARIO_KEYS:
        scenario = build_scenario(key, seed=seed)
        table.add_row(
            scenario.key,
            scenario.title,
            f"{scenario.n_rows:,}",
            f"{scenario.dataset.ate:+.4f}",
            scenario.outcome_unit,
        )
    console.print(table)
