"""DoFlow command line interface.

Phase 0 wires the entry point and the scenario inspection command; ``serve``,
``analyze`` and ``bench`` are declared but intentionally exit non-zero until their
implementation phases land, so no command can silently pretend to work.
"""

from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from doflow import __version__
from doflow.dgp.scenarios import SCENARIO_KEYS, build_scenario

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="DoFlow：本地 AI 因果推演与 What-If 决策沙盒",
)
console = Console()

PENDING_PHASE: dict[str, int] = {"serve": 3, "analyze": 3, "bench": 5}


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


def _pending(command: str) -> int:
    phase = PENDING_PHASE[command]
    console.print(
        f"[yellow]{command}[/yellow] 将在 Phase {phase} 交付，当前构建（Phase 0）不提供该功能。",
    )
    return 2


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="监听地址")] = "127.0.0.1",
    port: Annotated[int, typer.Option(envvar="DOFLOW_PORT", help="监听端口，默认 8001")] = 8001,
    reload: Annotated[bool, typer.Option(help="开发模式热重载")] = False,
) -> None:
    """启动本地因果推理 API 服务。"""
    del host, port, reload
    raise typer.Exit(code=_pending("serve"))


@app.command()
def analyze(
    data: Annotated[str, typer.Argument(help="CSV 或 Parquet 路径")],
    treatment: Annotated[str, typer.Option(help="干预列名")],
    outcome: Annotated[str, typer.Option(help="结果列名")],
) -> None:
    """离线运行发现 → 识别 → 估计 → 反驳全链路并导出报告。"""
    del data, treatment, outcome
    raise typer.Exit(code=_pending("analyze"))


@app.command()
def bench(
    algorithms: Annotated[str, typer.Option(help="逗号分隔的算法列表")] = "pc,ges,lingam,notears",
    export: Annotated[str, typer.Option(help="结果导出目录")] = "benchmarks/results",
) -> None:
    """运行跨算法 / 跨 LLM 基准评测并导出 LaTeX 表格。"""
    del algorithms, export
    raise typer.Exit(code=_pending("bench"))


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
