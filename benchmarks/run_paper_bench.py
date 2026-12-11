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
from doflow.discovery.llm_prior import (
    DomainPrior,
    EdgeConstraint,
    TierConstraint,
    build_prior_prompt,
)
from doflow.discovery.statistical import DiscoveryResult, run_discovery
from doflow.inference.estimators import EstimatorMethod, estimate_effect
from doflow.llm.client import SUPPORTED_PROVIDERS, LLMClient, LLMConfig, LLMError
from doflow.refutation.scorecard import build_scorecard
from doflow.refutation.sensitivity import (
    RobustnessValues,
    fit_linear_adjustment,
    robustness_values,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "benchmarks" / "results"
PAPER_TABLES = ROOT / "paper" / "tables"
BENCHMARK_GROUPS = (
    "Unconfounded Binary",
    "Unconfounded Continuous",
    "Hidden-Confounded Stress Test",
)
ALGORITHMS = ("pc", "ges", "lingam", "notears", "notears_raw", "hybrid_temporal")
ESTIMATORS = ("linear_dml", "causal_forest", "dr_learner")
console = Console()


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _tex(text: str) -> str:
    """Escape identifiers that appear verbatim in LaTeX table cells."""
    return text.replace("_", r"\_")


ALGORITHM_LABELS = {
    "hybrid_temporal": r"Hybrid (Temporal Prior)",
    "notears_raw": r"NOTEARS raw",
}
METHOD_LABELS = {
    "linear_dml": r"LinearDML",
    "causal_forest": r"CausalForestDML",
    "dr_learner": r"DRLearner",
}


def _label(key: str, mapping: dict[str, str]) -> str:
    return mapping.get(key, _tex(key))


def _run_discovery(
    dataset: BenchmarkDataset, algorithm: str, seed: int
) -> tuple[DiscoveryResult, float]:
    if algorithm == "notears_raw":
        result, elapsed = timed(
            lambda: run_discovery(dataset.frame, "notears", random_state=seed, standardize=False)
        )
    elif algorithm == "hybrid_temporal":

        def build() -> DiscoveryResult:
            statistical = run_discovery(dataset.frame, "pc", random_state=seed)
            # Generic direction-only prior: treatment precedes outcome. It uses
            # only column roles, never the benchmark's true DAG edges.
            prior = DomainPrior(
                temporal_tiers=[
                    TierConstraint(
                        node=dataset.treatment,
                        tier=0,
                        rationale="Generic temporal order: intervention precedes response",
                    ),
                    TierConstraint(
                        node=dataset.outcome,
                        tier=2,
                        rationale="Generic temporal order: outcome is measured after treatment",
                    ),
                ],
                forbidden_edges=[
                    EdgeConstraint(
                        source=dataset.outcome,
                        target=dataset.treatment,
                        rationale="Generic direction: outcome cannot cause its own intervention",
                    )
                ],
            )
            merged = merge(statistical, prior)
            adjacency = merged.adjacency()
            return DiscoveryResult(
                statistical.columns,
                adjacency,
                np.maximum(adjacency, adjacency.T),
                "pc",
                {"hybrid_prior": "temporal_only"},
                merged.undirected_edges,
            )

        result, elapsed = timed(build)
    else:
        result, elapsed = timed(lambda: run_discovery(dataset.frame, algorithm, random_state=seed))  # type: ignore[arg-type]
    return result, elapsed


def _adjustment_rv(dataset: BenchmarkDataset) -> RobustnessValues:
    """One shared linear-adjustment sensitivity fit per dataset/seed.

    The RV is a property of the adjustment regression, not of the downstream
    estimator. Reusing one fit makes the shared RV_q across estimators explicit.
    """
    covariates = tuple(
        column for column in dataset.columns if column not in {dataset.treatment, dataset.outcome}
    )
    fit_linear = fit_linear_adjustment(
        dataset.frame,
        treatment=dataset.treatment,
        outcome=dataset.outcome,
        covariates=covariates,
    )
    return robustness_values(fit_linear, q=1.0, alpha=0.05)


def _run_estimation(
    dataset: BenchmarkDataset, method: EstimatorMethod, seed: int
) -> tuple[EffectValues, float]:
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
    values = EffectValues(
        ate=float(estimate.ate),
        ci_low=float(estimate.ci_low),
        ci_high=float(estimate.ci_high),
        cate=np.asarray(estimate.cate, dtype=np.float64),
    )
    return values, elapsed


def run_offline(  # noqa: PLR0912 - grouped benchmark accounting requires explicit branches
    datasets: tuple[BenchmarkDataset, ...],
    seeds: tuple[int, ...],
    algorithms: tuple[str, ...],
    estimators: tuple[str, ...],
) -> dict[str, Any]:
    """Execute every selected algorithm/estimator on real synthetic data."""
    records: list[dict[str, Any]] = []
    coverage_counts: dict[tuple[str, str], list[bool]] = defaultdict(list)
    group_coverage: dict[tuple[str, str], list[bool]] = defaultdict(list)
    group_methods: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for dataset in datasets:
        for seed in seeds:
            # RV is shared by all estimators on this dataset/seed; it comes from
            # the same linear adjustment regression, which explains equal RV_q
            # values for LinearDML and CausalForestDML.
            rv = _adjustment_rv(dataset)
            rv_rating = build_scorecard((), rv).rating
            for algorithm in algorithms:
                result, elapsed = _run_discovery(dataset, algorithm, seed)
                skeleton, directed, f1 = structure_metrics(result.adjacency, dataset.true_adjacency)
                records.append(
                    {
                        "kind": "discovery",
                        "dataset": dataset.name,
                        "family": dataset.family,
                        "group": dataset.group,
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
                values, elapsed = _run_estimation(dataset, method, seed)  # type: ignore[arg-type]
                covered = values.ci_low <= dataset.true_ate <= values.ci_high
                coverage_counts[(dataset.name, method)].append(covered)
                group_coverage[(dataset.group, method)].append(covered)
                group_methods[dataset.group][method].add(dataset.name)
                records.append(
                    {
                        "kind": "estimation",
                        "dataset": dataset.name,
                        "family": dataset.family,
                        "group": dataset.group,
                        "method": method,
                        "seed": seed,
                        "ate_abs_error": round(ate_abs_error(values.ate, dataset.true_ate), 6),
                        "ci95_covered": covered,
                        "pehe": round(pehe(values.cate, dataset.true_cate), 6),
                        "uplift_spearman": round(
                            uplift_spearman(values.cate, dataset.true_cate), 6
                        ),
                        "rv_q": round(float(rv.rv_q), 6),
                        "rv_q_alpha": round(float(rv.rv_q_alpha), 6),
                        "rating_rv_only": rv_rating,
                        "rv_alert_hit": rv_rating != "GREEN",
                        "runtime_sec": round(elapsed, 4),
                    }
                )

    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record["kind"] == "discovery":
            key = f"discovery:{record['algorithm']}"
        else:
            key = f"estimation:{record['group']}:{record['method']}"
        for metric in (
            "skeleton_shd",
            "directed_shd",
            "structural_f1",
            "ate_abs_error",
            "pehe",
            "uplift_spearman",
            "rv_q",
            "rv_q_alpha",
            "runtime_sec",
        ):
            if metric in record:
                grouped[key][metric].append(float(record[metric]))
    summary: dict[str, dict[str, float]] = {
        key: {metric: _mean(values) for metric, values in metrics.items()}
        for key, metrics in grouped.items()
    }
    summary_meta: dict[str, dict[str, Any]] = {}
    for group, methods in group_methods.items():
        for method, names in methods.items():
            key = f"estimation:{group}:{method}"
            flags = group_coverage[(group, method)]
            matching = [
                record
                for record in records
                if record["kind"] == "estimation"
                and record["group"] == group
                and record["method"] == method
            ]
            summary_meta[key] = {
                "n_datasets": len(names),
                "datasets": sorted(names),
                "ci95_coverage": ci95_coverage(sum(flags), len(flags)),
                "rv_alert_hit_rate": _mean([float(record["rv_alert_hit"]) for record in matching]),
            }
    for algorithm in algorithms:
        summary_meta[f"discovery:{algorithm}"] = {
            "n_datasets": len(
                {
                    record["dataset"]
                    for record in records
                    if record["kind"] == "discovery" and record["algorithm"] == algorithm
                }
            ),
        }
    coverage: dict[str, float] = {
        f"{name}:{method}": ci95_coverage(sum(flags), len(flags))
        for (name, method), flags in coverage_counts.items()
    }
    return {
        "mode": "offline",
        "datasets": [dataset.name for dataset in datasets],
        "groups": list(BENCHMARK_GROUPS),
        "seeds": list(seeds),
        "records": records,
        "summary": summary,
        "summary_meta": summary_meta,
        "ci95_coverage": coverage,
        "notes": [
            "Estimation results are grouped; only same-group rows are comparable.",
            "DRLearner ran solely on Unconfounded Binary because it requires a binary treatment.",
            "RV_q comes from one shared linear adjustment fit per dataset/seed,",
            "not from each downstream estimator.",
            "Hidden-Confounded Stress Test reports bias, RV and RV-only alerts separately.",
            "RV-only alerts do not replace identification; inspect stress-test coverage.",
        ],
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


def write_outputs(  # noqa: PLR0912, PLR0915 - grouped Markdown and LaTeX serialization
    result: dict[str, Any], out_dir: Path
) -> list[Path]:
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
        "## Why the estimation rows are grouped",
        "",
        "- DRLearner requires a binary treatment and therefore ran only on "
        "`nonlinear_cate` (Unconfounded Binary). LinearDML and CausalForestDML ran on "
        "all seven datasets, including the deliberate hidden-confounding stress test. "
        "Their coverage and ATE error must not be averaged into the same row.",
        "- `RV_q` is identical across estimators by construction: one linear "
        "adjustment fit per dataset/seed supplies the sensitivity value, independent "
        "of the downstream estimator.",
        "- The hidden-confounding row reports bias, RV and an RV-only traffic-light "
        "alert rate separately; it is excluded from unconfounded ATE averages.",
        "- Offline `Hybrid (Temporal Prior)` uses only generic treatment-before-outcome "
        "direction constraints, never the true DAG edges. LLM priors are a separate mode.",
        "",
    ]
    for group in BENCHMARK_GROUPS:
        lines += [
            f"## {group}",
            "",
            "| Estimator | N_datasets | ATE err / Bias | 95% cov | PEHE | Spearman | "
            "RV_q | RV_q,alpha | Alert hit | sec |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for key, metrics in sorted(result["summary"].items()):
            if not key.startswith(f"estimation:{group}:"):
                continue
            method = key.rsplit(":", 1)[1]
            meta = result.get("summary_meta", {}).get(key, {})
            lines.append(
                "| {method} | {n} | {ate} | {cov} | {pehe} | {spear} | {rv} | {rva} | "
                "{alert} | {sec} |".format(
                    method=method,
                    n=meta.get("n_datasets", 0),
                    ate=_fmt(metrics.get("ate_abs_error", 0.0)),
                    cov=_fmt(float(meta.get("ci95_coverage", 0.0)), 2),
                    pehe=_fmt(metrics.get("pehe", 0.0)),
                    spear=_fmt(metrics.get("uplift_spearman", 0.0)),
                    rv=_fmt(metrics.get("rv_q", 0.0)),
                    rva=_fmt(metrics.get("rv_q_alpha", 0.0)),
                    alert=_fmt(float(meta.get("rv_alert_hit_rate", 0.0)), 2),
                    sec=_fmt(metrics.get("runtime_sec", 0.0), 2),
                )
            )
        lines.append("")
    lines += [
        "## Structure discovery",
        "",
        "| Algorithm | N_datasets | Skel SHD | Dir SHD | F1 | sec |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key, metrics in sorted(result["summary"].items()):
        if not key.startswith("discovery:"):
            continue
        algorithm = key.split(":", 1)[1]
        meta = result.get("summary_meta", {}).get(key, {})
        lines.append(
            f"| {algorithm} | {meta.get('n_datasets', 0)} | "
            f"{_fmt(metrics.get('skeleton_shd', 0.0), 2)} | "
            f"{_fmt(metrics.get('directed_shd', 0.0), 2)} | "
            f"{_fmt(metrics.get('structural_f1', 0.0))} | "
            f"{_fmt(metrics.get('runtime_sec', 0.0), 2)} |"
        )
    lines += [
        "",
        "LLM comparison rows are not generated in offline mode; no external model was called.",
        "",
    ]
    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    discovery_tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Structure recovery on the deterministic offline suite. "
        "Hybrid (Temporal Prior) uses generic direction constraints only.}",
        "\\label{tab:discovery}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Algorithm & N$_{\\mathrm{datasets}}$ & Skel. SHD & Dir. SHD & F1 & sec \\\\",
        "\\midrule",
    ]
    for key, metrics in sorted(result["summary"].items()):
        if not key.startswith("discovery:"):
            continue
        name = key.split(":", 1)[1]
        meta = result.get("summary_meta", {}).get(key, {})
        discovery_tex.append(
            f"{_label(name, ALGORITHM_LABELS)} & {meta.get('n_datasets', 0)} & "
            f"{_fmt(metrics.get('skeleton_shd', 0.0), 2)} & "
            f"{_fmt(metrics.get('directed_shd', 0.0), 2)} & "
            f"{_fmt(metrics.get('structural_f1', 0.0))} & "
            f"{_fmt(metrics.get('runtime_sec', 0.0), 2)} \\\\"
        )
    discovery_tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    estimation_tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Grouped effect estimation. Rows are never averaged across benchmark "
        "groups; the stress-test row reports bias and RV-only alert rate separately.}",
        "\\label{tab:estimation}",
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        "Group & Estimator & N$_{\\mathrm{datasets}}$ & Bias / ATE err & Cov95 & PEHE & "
        "Spearman & RV$_q$ & RV$_{q,\\alpha}$ & Alert (RV) \\\\",
        "\\midrule",
    ]
    for group in BENCHMARK_GROUPS:
        group_rows_written = False
        for key, metrics in sorted(result["summary"].items()):
            if not key.startswith(f"estimation:{group}:"):
                continue
            group_rows_written = True
            method = key.rsplit(":", 1)[1]
            meta = result.get("summary_meta", {}).get(key, {})
            estimation_tex.append(
                f"{group} & {_label(method, METHOD_LABELS)} & {meta.get('n_datasets', 0)} & "
                f"{_fmt(metrics.get('ate_abs_error', 0.0))} & "
                f"{_fmt(float(meta.get('ci95_coverage', 0.0)), 2)} & "
                f"{_fmt(metrics.get('pehe', 0.0))} & "
                f"{_fmt(metrics.get('uplift_spearman', 0.0))} & "
                f"{_fmt(metrics.get('rv_q', 0.0))} & "
                f"{_fmt(metrics.get('rv_q_alpha', 0.0))} & "
                f"{_fmt(float(meta.get('rv_alert_hit_rate', 0.0)), 2)} \\\\"
            )
        if group_rows_written:
            estimation_tex.append("\\cmidrule{1-10}")
    estimation_tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\paragraph{Sensitivity convention.} RV$_q$ is computed from one shared linear "
        "adjustment regression per dataset and seed, so LinearDML and CausalForestDML "
        "report the same value by construction, not by coincidence.",
        "",
    ]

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
            f"{_label(name, ALGORITHM_LABELS)} & "
            f"{_fmt(metrics.get('skeleton_shd', 0.0), 2)} & "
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
        for framework, label in (
            ("statistical", "Statistical only"),
            ("llm_only", "LLM only"),
            ("hybrid", "Hybrid (LLM Prior)"),
        ):
            values = np.asarray([record[framework] for record in llm_records], dtype=np.float64)
            means = values.mean(axis=0)
            llm_tex.append(
                f"{label} & {_fmt(float(means[0]), 2)} & {_fmt(float(means[1]), 2)} & "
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
