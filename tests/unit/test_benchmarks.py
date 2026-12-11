"""Deterministic benchmark suite and real paper-table generation."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from benchmarks.datasets import build_benchmark_datasets
from benchmarks.metrics import ate_abs_error, ci95_coverage, pehe, uplift_spearman
from benchmarks.run_paper_bench import run_llm, run_offline, write_outputs


def test_benchmark_datasets_are_deterministic_and_carry_truth() -> None:
    first = build_benchmark_datasets(n=300, quick=True)
    second = build_benchmark_datasets(n=300, quick=True)
    for left, right in zip(first, second, strict=True):

        def digest(dataset: object) -> str:
            frame = dataset.frame.to_numpy().tobytes()  # type: ignore[attr-defined]
            adjacency = dataset.true_adjacency.tobytes()  # type: ignore[attr-defined]
            return hashlib.sha256(frame + adjacency).hexdigest()

        assert digest(left) == digest(right)
        assert left.true_ate == right.true_ate
        assert left.true_cate.shape == (left.n_rows,)
        assert left.frame.shape[0] == left.n_rows


def test_asia_like_true_total_effect_matches_path_sum() -> None:
    dataset = build_benchmark_datasets(n=300, quick=True)[0]
    assert dataset.name == "asia_like"
    # smoking -> lung_cancer -> dyspnea (1.1*0.6) + smoking -> bronchitis -> dyspnea (0.8*0.9)
    assert dataset.true_ate == pytest.approx(1.38, abs=1e-9)


def test_metric_helpers() -> None:
    assert ate_abs_error(2.1, 2.0) == pytest.approx(0.1)
    assert ci95_coverage(9, 10) == pytest.approx(0.9)
    assert pehe(np.array([1.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(np.sqrt(2.0))
    assert uplift_spearman(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == pytest.approx(1.0)


def test_offline_bench_writes_real_results_and_tables() -> None:
    datasets = build_benchmark_datasets(n=300, quick=True)
    result = run_offline(datasets, (20261211,), ("pc",), ("linear_dml",))
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        output = Path(directory)
        paths = write_outputs(result, output)
        assert len(paths) == 6
        payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
        assert payload["mode"] == "offline"
        assert len(payload["records"]) > 0
        assert all("runtime_sec" in record for record in payload["records"])
    llm_table = (Path(__file__).resolve().parents[2] / "paper" / "tables" / "llm.tex").read_text(
        encoding="utf-8"
    )
    assert "Not executed (offline mode)" in llm_table
    discovery_table = (
        Path(__file__).resolve().parents[2] / "paper" / "tables" / "discovery.tex"
    ).read_text(encoding="utf-8")
    assert "\\begin{tabular}" in discovery_table


def test_llm_jsonl_resume_skips_completed_keys() -> None:
    dataset = build_benchmark_datasets(n=100, quick=True)[0]
    seed = 20261211
    key = f"openai:gpt-test|{dataset.name}|{seed}"
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        output = Path(directory)
        (output / "llm_prior_stream.jsonl").write_text(
            json.dumps({"key": key, "status": "ok", "model": "openai:gpt-test"}) + "\n",
            encoding="utf-8",
        )
        stream = run_llm(
            (dataset,),
            (seed,),
            ("openai:gpt-test",),
            output,
            resume=True,
            limit=1,
        )
        assert stream.read_text(encoding="utf-8").count('"key"') == 1
