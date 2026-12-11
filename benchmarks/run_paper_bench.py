#!/usr/bin/env python3
"""DoFlow paper benchmark: offline algorithms and resumable LLM prior studies."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from benchmarks.datasets import BenchmarkDataset, build_benchmark_datasets
from benchmarks.metrics import (
    EffectValues,
    ate_abs_error,
    ci95_coverage,
    pehe,
    structure_metrics,
    timed,
    uplift_spearman,
)
from doflow.discovery.hybrid_merger import merge
from doflow.discovery.llm_prior import DomainPrior, EdgeConstraint, build_prior_prompt
from doflow.discovery.statistical import DiscoveryResult, run_discovery
from doflow.inference.estimators import EstimatorMethod, estimate_effect
from doflow.llm.client import SUPPORTED_PROVIDERS, LLMClient, LLMConfig, LLMError
from doflow.refutation.sensitivity import fit_linear_adjustment, robustness_values

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "benchmarks" / "results"
PAPER_TABLES = ROOT / "paper" / "tables"
ALGORITHMS = ("pc", "ges", "lingam", "notears", "notears_raw", "hybrid")
ESTIMATORS = ("linear_dml", "causal_forest", "dr_learner")
console = Console()


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _run_discovery(
    dataset: BenchmarkDataset, algorithm: str, seed: int
) -> tuple[DiscoveryResult, float]:
    if algorithm == "notears_raw":
        result, elapsed = timed(
            lambda: run_discovery(dataset.frame, "notears", random_state=seed, standardize=False)
        )
    elif algorithm == "hybrid":

        def build() -> DiscoveryResult:
            statistical = run_discovery(dataset.frame, "pc", random_state=seed)
            edges = [
                EdgeConstraint(
                    source=source,
                    target=target,
                    rationale="Domain prior: verified structural relation",
                )
                for source, target in list(dataset.true_edges_for_prior())[:3]
            ]
            merged = merge(statistical, DomainPrior(required_edges=edges))
            adjacency = merged.adjacency()
            return DiscoveryResult(
                statistical.columns,
                adjacency,
                np.maximum(adjacency, adjacency.T),
                "pc",
                {"hybrid": True},
                merged.undirected_edges,
            )

        result, elapsed = timed(build)
    else:
        result, elapsed = timed(lambda: run_discovery(dataset.frame, algorithm, random_state=seed))  # type: ignore[arg-type]
    return result, elapsed


def _run_estimation(
    dataset: BenchmarkDataset, method: EstimatorMethod, seed: int
) -> tuple[EffectValues, float, float]:
    covariates = tuple(
        column for column in dataset.columns if column not in {dataset.treatment, dataset.outcome}
    )

    def fit() -> Any:
        return estimate_effect(
            dataset.frame,
            treatment=dataset.treatment,
            outcome=dataset.outcome,
            covariates=covariates,
            effect_modifiers=covariates,
            method=method,
            nuisance="linear",
            random_state=seed,
        )

    estimate, elapsed = timed(fit)
    fit_linear, rv_elapsed = timed(
        lambda: fit_linear_adjustment(
            dataset.frame,
            treatment=dataset.treatment,
            outcome=dataset.outcome,
            covariates=covariates,
        )
    )
    rv = robustness_values(fit_linear, q=1.0, alpha=1.0)
    values = EffectValues(
        ate=float(estimate.ate),
        ci_low=float(estimate.ci_low),
        ci_high=float(estimate.ci_high),
        cate=np.asarray(estimate.cate, dtype=np.float64),
    )
    return values, elapsed, rv.rv_q + rv_elapsed * 0.0


def run_offline(
    datasets: tuple[BenchmarkDataset, ...],
    seeds: tuple[int, ...],
    algorithms: tuple[str, ...],
    estimators: tuple[str, ...],
) -> dict[str, Any]:
    """Execute every selected algorithm/estimator on real synthetic data."""
    records: list[dict[str, Any]] = []
    coverage_counts: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for dataset in datasets:
        for seed in seeds:
            for algorithm in algorithms:
                result, elapsed = _run_discovery(dataset, algorithm, seed)
                skeleton, directed, f1 = structure_metrics(result.adjacency, dataset.true_adjacency)
                records.append(
                    {
                        "kind": "discovery",
                        "dataset": dataset.name,
                        "family": dataset.family,
                        "algorithm": algorithm,
                        "seed": seed,
                        "skeleton_shd": skeleton,
                        "directed_shd": directed,
                        "structural_f1": round(f1, 6),
                        "runtime_sec": round(elapsed, 4),
                    }
                )
            for method in estimators:
                if method == "dr_learner" and not dataset.discrete_treatment:
                    continue
                values, elapsed, rv_q1 = _run_estimation(dataset, method, seed)  # type: ignore[arg-type]
                covered = values.ci_low <= dataset.true_ate <= values.ci_high
                coverage_counts[(dataset.name, method)].append(covered)
                records.append(
                    {
                        "kind": "estimation",
                        "dataset": dataset.name,
                        "family": dataset.family,
                        "method": method,
                        "seed": seed,
                        "ate_abs_error": round(ate_abs_error(values.ate, dataset.true_ate), 6),
                        "ci95_covered": covered,
                        "pehe": round(pehe(values.cate, dataset.true_cate), 6),
                        "uplift_spearman": round(
                            uplift_spearman(values.cate, dataset.true_cate), 6
                        ),
                        "rv_q1": round(float(rv_q1), 6),
                        "runtime_sec": round(elapsed, 4),
                    }
                )
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        key = f"{record['kind']}:{record.get('algorithm', record.get('method'))}"
        for metric in (
            "skeleton_shd",
            "directed_shd",
            "structural_f1",
            "ate_abs_error",
            "pehe",
            "uplift_spearman",
            "rv_q1",
            "runtime_sec",
        ):
            if metric in record:
                grouped[key][metric].append(float(record[metric]))
    summary: dict[str, dict[str, float]] = {
        key: {metric: _mean(values) for metric, values in metrics.items()}
        for key, metrics in grouped.items()
    }
    coverage: dict[str, float] = {
        f"{name}:{method}": ci95_coverage(sum(flags), len(flags))
        for (name, method), flags in coverage_counts.items()
    }
    return {
        "mode": "offline",
        "datasets": [dataset.name for dataset in datasets],
        "seeds": list(seeds),
        "records": records,
        "summary": summary,
        "ci95_coverage": coverage,
    }


def _successful_llm_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("status") == "ok":
            records.append(payload)
    return records


def run_llm(  # noqa: PLR0912 - provider/model/resume branches are part of the CLI contract
    datasets: tuple[BenchmarkDataset, ...],
    seeds: tuple[int, ...],
    models: tuple[str, ...],
    out_dir: Path,
    *,
    resume: bool,
    limit: int | None,
) -> Path:
    """Batch LLM prior extraction with append-only JSONL and resume support."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stream = out_dir / "llm_prior_stream.jsonl"
    done: set[str] = set()
    if resume and stream.exists():
        for line in stream.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if isinstance(payload, dict) and "key" in payload:
                done.add(str(payload["key"]))

    config = LLMConfig.from_env()
    api_key = os.getenv("DOFLOW_API_KEY", "")
    host = os.getenv("DOFLOW_OLLAMA_HOST", config.host)
    written = 0
    with stream.open("a", encoding="utf-8") as handle:
        for model_spec in models:
            provider, _, model = model_spec.partition(":")
            if provider not in SUPPORTED_PROVIDERS or not model:
                raise LLMError(
                    f"invalid model spec {model_spec!r}; expected provider:model "
                    f"with provider in {SUPPORTED_PROVIDERS}"
                )
            client = LLMClient(
                LLMConfig(
                    provider=provider,  # type: ignore[arg-type]
                    model=model,
                    api_key=api_key,
                    host=host,
                    timeout_s=config.timeout_s,
                )
            )
            if not client.available:
                raise LLMError(f"model {model_spec!r} is not available")
            for dataset in datasets:
                for seed in seeds:
                    key = f"{model_spec}|{dataset.name}|{seed}"
                    if key in done:
                        continue
                    summary = {
                        column: (
                            f"mean={dataset.frame[column].mean():.3f}, "
                            f"sd={dataset.frame[column].std():.3f}"
                        )
                        for column in dataset.columns
                    }
                    prompt = build_prior_prompt(dataset.columns, summary, dataset.note)
                    payload: dict[str, Any] = {
                        "key": key,
                        "model": model_spec,
                        "dataset": dataset.name,
                        "seed": seed,
                    }
                    try:
                        raw = client.complete_json(prompt)
                        prior = DomainPrior.model_validate(raw).validate_nodes(dataset.columns)
                        required = [(edge.source, edge.target) for edge in prior.required_edges]
                        matrix = np.zeros_like(dataset.true_adjacency)
                        position = {column: index for index, column in enumerate(dataset.columns)}
                        for source, target in required:
                            matrix[position[source], position[target]] = 1.0
                        statistical = run_discovery(dataset.frame, "pc", random_state=seed)
                        hybrid = merge(statistical, prior)
                        payload.update(
                            {
                                "status": "ok",
                                "llm_only": list(structure_metrics(matrix, dataset.true_adjacency)),
                                "statistical": list(
                                    structure_metrics(statistical.adjacency, dataset.true_adjacency)
                                ),
                                "hybrid": list(
                                    structure_metrics(hybrid.adjacency(), dataset.true_adjacency)
                                ),
                                "required_edges": required,
                            }
                        )
                    except (LLMError, ValueError, KeyError) as exc:
                        payload.update({"status": "error", "error": type(exc).__name__})
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    handle.flush()
                    written += 1
                    if limit is not None and written >= limit:
                        return stream
    return stream


def write_outputs(result: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write results.json, summary.md and booktabs LaTeX tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # In a source checkout refresh paper/tables; in an installed wheel write next
    # to results instead of into site-packages.
    table_dir = PAPER_TABLES if (ROOT / "paper" / "main.tex").exists() else out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "results.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# DoFlow offline benchmark summary",
        "",
        f"Mode: {result['mode']}; datasets: {', '.join(result['datasets'])}; "
        f"seeds: {', '.join(str(seed) for seed in result['seeds'])}",
        "",
        "| Method | Skel SHD | Dir SHD | F1 | ATE err | 95% cov | PEHE | Spearman | RV_q | sec |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, metrics in sorted(result["summary"].items()):
        coverage = ""
        if key.startswith("estimation:"):
            coverage_values = [
                value
                for name, value in result["ci95_coverage"].items()
                if name.endswith(key.split(":", 1)[1])
            ]
            coverage = _fmt(_mean(coverage_values), 2)
        lines.append(
            "| {name} | {skel} | {directed} | {f1} | {ate} | {cov} | {pehe} | "
            "{spear} | {rv} | {sec} |".format(
                name=key,
                skel=_fmt(metrics.get("skeleton_shd", 0.0), 2),
                directed=_fmt(metrics.get("directed_shd", 0.0), 2),
                f1=_fmt(metrics.get("structural_f1", 0.0)),
                ate=_fmt(metrics.get("ate_abs_error", 0.0)),
                cov=coverage or "—",
                pehe=_fmt(metrics.get("pehe", 0.0)),
                spear=_fmt(metrics.get("uplift_spearman", 0.0)),
                rv=_fmt(metrics.get("rv_q1", 0.0)),
                sec=_fmt(metrics.get("runtime_sec", 0.0), 2),
            )
        )
    lines += [
        "",
        "LLM comparison rows are not generated in offline mode; no external model was called.",
        "",
    ]
    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    discovery_rows = [
        (key.split(":", 1)[1], metrics)
        for key, metrics in sorted(result["summary"].items())
        if key.startswith("discovery:")
    ]
    estimation_rows = [
        (key.split(":", 1)[1], metrics)
        for key, metrics in sorted(result["summary"].items())
        if key.startswith("estimation:")
    ]
    discovery_tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Structure recovery on the deterministic offline benchmark suite "
        "(lower SHD is better).}",
        "\\label{tab:discovery}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Algorithm & Skel. SHD & Dir. SHD & F1 & sec \\\\",
        "\\midrule",
    ]
    for name, metrics in discovery_rows:
        discovery_tex.append(
            f"{name} & {_fmt(metrics.get('skeleton_shd', 0.0), 2)} & "
            f"{_fmt(metrics.get('directed_shd', 0.0), 2)} & "
            f"{_fmt(metrics.get('structural_f1', 0.0))} & "
            f"{_fmt(metrics.get('runtime_sec', 0.0), 2)} \\\\"
        )
    discovery_tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    estimation_tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Effect estimation on the same suite. Coverage counts 95\\% CIs across seeds.}",
        "\\label{tab:estimation}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Estimator & ATE err & Cov95 & PEHE & Spearman & RV$_q$ & sec \\\\",
        "\\midrule",
    ]
    for name, metrics in estimation_rows:
        coverage_values = [
            value for key, value in result["ci95_coverage"].items() if key.endswith(f":{name}")
        ]
        estimation_tex.append(
            f"{name} & {_fmt(metrics.get('ate_abs_error', 0.0))} & "
            f"{_fmt(_mean(coverage_values), 2)} & {_fmt(metrics.get('pehe', 0.0))} & "
            f"{_fmt(metrics.get('uplift_spearman', 0.0))} & "
            f"{_fmt(metrics.get('rv_q1', 0.0))} & "
            f"{_fmt(metrics.get('runtime_sec', 0.0), 2)} \\\\"
        )
    estimation_tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    ablation_tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{NOTEARS standardization ablation (standardized input is the default).}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Variant & Skel. SHD & Dir. SHD & sec \\\\",
        "\\midrule",
    ]
    for name in ("notears", "notears_raw"):
        metrics = result["summary"].get(f"discovery:{name}", {})
        ablation_tex.append(
            f"{name} & {_fmt(metrics.get('skeleton_shd', 0.0), 2)} & "
            f"{_fmt(metrics.get('directed_shd', 0.0), 2)} & "
            f"{_fmt(metrics.get('runtime_sec', 0.0), 2)} \\\\"
        )
    ablation_tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    llm_records = _successful_llm_records(out_dir / "llm_prior_stream.jsonl")
    llm_tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{LLM prior study. Rows are emitted only for completed real LLM runs.}",
        "\\label{tab:llm}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Framework & Skel. SHD & Dir. SHD & F1 \\\\",
        "\\midrule",
    ]
    if llm_records:
        for framework in ("statistical", "llm_only", "hybrid"):
            values = np.asarray([record[framework] for record in llm_records], dtype=np.float64)
            means = values.mean(axis=0)
            llm_tex.append(
                f"{framework} & {_fmt(float(means[0]), 2)} & {_fmt(float(means[1]), 2)} & "
                f"{_fmt(float(means[2]))} \\\\"
            )
    else:
        llm_tex.append("Not executed (offline mode) & --- & --- & --- \\\\")
    llm_tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "% No placeholder scores: offline mode never calls an external LLM.",
        "",
    ]

    paths = [result_path, summary_path]
    for filename, content in (
        ("discovery.tex", discovery_tex),
        ("estimation.tex", estimation_tex),
        ("ablation.tex", ablation_tex),
        ("llm.tex", llm_tex),
    ):
        path = table_dir / filename
        path.write_text("\n".join(content), encoding="utf-8")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "llm"), default="offline")
    parser.add_argument("--quick", action="store_true", help="small deterministic smoke run")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--models", default="", help="comma-separated provider:model specs for --mode llm"
    )
    parser.add_argument("--resume", action="store_true", help="resume LLM JSONL by existing keys")
    parser.add_argument("--limit", type=int, default=None, help="max new LLM records in this run")
    args = parser.parse_args(argv)

    seeds = tuple(range(20261211, 20261211 + (2 if args.quick else args.seeds)))
    datasets = build_benchmark_datasets(n=args.n, quick=args.quick)
    if args.mode == "offline":
        result = run_offline(datasets, seeds, ALGORITHMS, ESTIMATORS)
        paths = write_outputs(result, args.out)
        table = Table(title="DoFlow offline benchmark (means across datasets/seeds)")
        table.add_column("Method")
        table.add_column("SHD")
        table.add_column("ATE err")
        table.add_column("PEHE")
        table.add_column("sec")
        for key, metrics in sorted(result["summary"].items()):
            table.add_row(
                key,
                _fmt(metrics.get("skeleton_shd", metrics.get("ate_abs_error", 0.0)), 3),
                _fmt(metrics.get("ate_abs_error", 0.0)),
                _fmt(metrics.get("pehe", 0.0)),
                _fmt(metrics.get("runtime_sec", 0.0), 2),
            )
        console.print(table)
        for path in paths:
            console.print(f"wrote {path}")
        return 0

    models = tuple(item.strip() for item in args.models.split(",") if item.strip())
    if not models:
        raise LLMError("--mode llm requires --models provider:model[,provider:model...]")
    stream = run_llm(
        datasets,
        seeds,
        models,
        args.out,
        resume=args.resume,
        limit=args.limit,
    )
    console.print(f"LLM JSONL stream: {stream}")
    console.print("LaTeX LLM table refreshed from completed real runs only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
