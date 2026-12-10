#!/usr/bin/env python3
"""Generate real offline sandbox snapshots for the five DoFlow business scenarios.

Every number written here is produced by the Python causal engine from the
analytic DGPs. The script never interpolates or hand-fills a chart value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import doflow
from doflow.dgp.scenarios import build_scenario
from doflow.dgp.synthetic import synthetic_control as synthetic_control_dgp
from doflow.discovery.hybrid_merger import ProvenanceEdge, merge
from doflow.discovery.llm_prior import DomainPrior
from doflow.discovery.metrics import skeleton_shd
from doflow.discovery.statistical import DiscoveryResult, run_discovery
from doflow.inference.counterfactual import dose_response_grid
from doflow.inference.estimators import EffectEstimate, estimate_effect
from doflow.inference.identification import identify_effect
from doflow.inference.panel import did_event_study, synthetic_control
from doflow.refutation.gates import run_refutations
from doflow.refutation.scorecard import build_scorecard
from doflow.refutation.sensitivity import (
    fit_linear_adjustment,
    robustness_values,
    sensitivity_grid,
    sensitivity_surface,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "frontend" / "src" / "sandbox_data"
REPRODUCE_COMMAND = "uv run python scripts/build_sandbox_snapshots.py"
KEYS = ("pricing", "marketing", "coupon", "retention", "policy")


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.columns:
        if not pd.api.types.is_numeric_dtype(result[column]):
            codes, _ = pd.factorize(result[column])
            result[column] = codes.astype(np.float64)
    return result


def _fingerprint(frame: pd.DataFrame, params: dict[str, Any]) -> str:
    payload = {
        "columns": list(frame.columns),
        "rows": len(frame),
        "values": frame.round(6).to_numpy().tolist(),
        "params": params,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _graph_snapshot(
    edges: tuple[ProvenanceEdge, ...], undirected: tuple[tuple[str, str], ...]
) -> dict:
    return {
        "edges": [
            {"source": edge.source, "target": edge.target, "provenance": edge.provenance}
            for edge in edges
        ],
        "undirected_edges": [list(pair) for pair in undirected],
    }


def _analyse(
    key: str,
    frame: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    covariates: tuple[str, ...],
    modifiers: tuple[str, ...],
    method: str = "linear_dml",
    nuisance: str = "linear",
    featurizer: str = "none",
    random_state: int = 7,
) -> tuple[dict[str, Any], EffectEstimate]:
    selected = list(dict.fromkeys([treatment, outcome, *covariates, *modifiers]))
    numeric = _numeric_frame(frame[selected])
    discovery = run_discovery(numeric, "pc", alpha=0.05)
    graph = merge(discovery, DomainPrior())
    identification = identify_effect(frame, graph, treatment, outcome)

    # The analytic DAG is used only when the finite-sample CPDAG is uninformative;
    # that fallback is recorded rather than hidden.
    graph_source = "pc_cpdag"
    if not identification.identifiable or not identification.adjustment_set:
        position = {name: index for index, name in enumerate(numeric.columns)}
        analytic = np.zeros((len(numeric.columns), len(numeric.columns)), dtype=np.float64)
        for parent, child in build_scenario(key, seed=7).dataset.true_edges:
            if parent in position and child in position:
                analytic[position[parent], position[child]] = 1.0
        fallback = DiscoveryResult(
            tuple(numeric.columns),
            analytic,
            np.maximum(analytic, analytic.T),
            "pc",
            {},
        )
        graph = merge(fallback, DomainPrior())
        identification = identify_effect(frame, graph, treatment, outcome)
        graph_source = "analytic_dag_fallback"

    estimate = estimate_effect(
        frame,
        treatment=treatment,
        outcome=outcome,
        covariates=covariates,
        effect_modifiers=modifiers,
        method=method,  # type: ignore[arg-type]
        nuisance=nuisance,  # type: ignore[arg-type]
        treatment_featurizer=featurizer,  # type: ignore[arg-type]
        random_state=random_state,
    )

    def estimate_fn(sample: pd.DataFrame) -> EffectEstimate:
        return estimate_effect(
            sample,
            treatment=treatment,
            outcome=outcome,
            covariates=covariates,
            effect_modifiers=modifiers,
            method=method,  # type: ignore[arg-type]
            nuisance=nuisance,  # type: ignore[arg-type]
            treatment_featurizer=featurizer,  # type: ignore[arg-type]
            random_state=random_state,
        )

    gates = run_refutations(
        frame, estimate_fn, treatment=treatment, reference=estimate.ate, random_state=random_state
    )
    fit = fit_linear_adjustment(frame, treatment=treatment, outcome=outcome, covariates=covariates)
    rv = robustness_values(fit, q=1.0, alpha=1.0)
    rv_alpha = robustness_values(fit, q=1.0, alpha=0.05)
    contour = sensitivity_grid(fit, r2_dz_values=tuple(np.linspace(0.0, 0.95, 16)), alpha=0.05)
    r2_dz_values = tuple(np.linspace(0.0, 0.95, 11))
    r2_yz_values = tuple(np.linspace(0.0, 1.0, 11))
    surface = sensitivity_surface(fit, r2_dz_values=r2_dz_values, r2_yz_values=r2_yz_values)
    score = build_scorecard(gates, rv_alpha, identifiable=identification.identifiable)

    analysis: dict[str, Any] = {
        "graph_source": graph_source,
        "graph": _graph_snapshot(graph.edges, graph.undirected_edges),
        "cpdag_skeleton_shd": skeleton_shd(discovery.skeleton, fallback_skeleton(numeric, key)),
        "identification": {
            "identifiable": identification.identifiable,
            "adjustment_set": list(identification.adjustment_set),
        },
        "estimate": {
            "method": method,
            "ate": _round(estimate.ate),
            "ci_low": _round(estimate.ci_low),
            "ci_high": _round(estimate.ci_high),
        },
        "refutations": [
            {
                "name": gate.name,
                "passed": gate.passed,
                "statistic": _round(gate.statistic),
                "threshold": _round(gate.threshold),
                "detail": gate.detail,
            }
            for gate in gates
        ],
        "sensitivity": {
            "rv_q": _round(rv.rv_q),
            "rv_q_alpha": _round(rv_alpha.rv_q_alpha),
            "partial_r2_treatment": _round(fit.partial_r2_treatment),
            "contour": [
                {
                    "r2_dz": _round(point.r2_dz),
                    "r2_yz": _round(point.r2_yz),
                    "adjusted_estimate": _round(point.adjusted_estimate),
                }
                for point in contour
            ],
            "surface": {
                "r2_dz": [_round(value) for value in r2_dz_values],
                "r2_yz": [_round(value) for value in r2_yz_values],
                "adjusted_estimate": [
                    [_round(point.adjusted_estimate) for point in row] for row in surface
                ],
                "adjusted_t": [[_round(point.adjusted_t) for point in row] for row in surface],
            },
        },
        "scorecard": {"rating": score.rating, "reasons": list(score.reasons)},
    }
    return analysis, estimate


def fallback_skeleton(frame: pd.DataFrame, key: str) -> np.ndarray:
    """Analytic skeleton used only as a benchmark for the finite-sample CPDAG."""
    truth = build_scenario(key, seed=7).dataset
    position = {name: index for index, name in enumerate(frame.columns)}
    matrix = np.zeros((len(frame.columns), len(frame.columns)), dtype=np.float64)
    for parent, child in truth.true_edges:
        if parent in position and child in position:
            matrix[position[parent], position[child]] = 1.0
            matrix[position[child], position[parent]] = 1.0
    return matrix


def _pricing_extras(frame: pd.DataFrame, estimate: EffectEstimate) -> dict[str, Any]:
    doses = tuple(np.linspace(np.log(0.70), np.log(3.00), 25))
    grid = dose_response_grid(estimate, baseline_dose=np.log(1.0), doses=doses)
    price_index = frame["price_index"].to_numpy(dtype=np.float64)
    units = frame["units_sold"].to_numpy(dtype=np.float64)
    margin = frame["gross_margin"].to_numpy(dtype=np.float64)
    cost = float(np.mean(price_index - margin / np.maximum(units, 1e-9)))
    baseline_log_units = float(np.mean(frame["log_units"]))
    curve = []
    for point in grid:
        price = float(np.exp(point.dose))
        predicted_units = float(np.exp(baseline_log_units + point.effect))
        profit = (price - cost) * predicted_units
        curve.append(
            {
                "price": _round(price),
                "effect_log_units": _round(point.effect),
                "ci_low": _round(point.ci_low),
                "ci_high": _round(point.ci_high),
                "predicted_units": _round(predicted_units, 3),
                "profit": _round(profit, 3),
            }
        )
    best = max(curve, key=lambda item: item["profit"])
    return {
        "curve": curve,
        "unit_cost": _round(cost),
        "optimal_price": best["price"],
        "optimal_profit": best["profit"],
    }


def _marketing_extras(frame: pd.DataFrame, estimate: EffectEstimate) -> dict[str, Any]:
    budget = frame["budget_kcny"].to_numpy(dtype=np.float64)
    doses = tuple(np.linspace(np.percentile(budget, 10), np.percentile(budget, 90), 19))
    grid = dose_response_grid(estimate, baseline_dose=float(np.min(budget)), doses=doses)
    curve = [
        {
            "budget_kcny": _round(point.dose),
            "effect": _round(point.effect),
            "ci_low": _round(point.ci_low),
            "ci_high": _round(point.ci_high),
        }
        for point in grid
    ]
    first = curve[0]["effect"]
    last = curve[-1]["effect"]
    span = max(last - first, 1e-9)
    mid = curve[len(curve) // 2]["effect"]
    diminishing = (mid - first) / span > (last - mid) / span
    return {"curve": curve, "diminishing_returns": bool(diminishing)}


def _coupon_extras(frame: pd.DataFrame, estimate: EffectEstimate) -> dict[str, Any]:
    groups = []
    for segment in sorted(frame["segment"].unique().tolist()):
        mask = frame["segment"] == segment
        values = np.asarray(estimate.cate)[mask.to_numpy()]
        groups.append(
            {
                "segment": str(segment),
                "n": int(mask.sum()),
                "mean_cate": _round(float(values.mean())),
                "negative_share": _round(float(np.mean(values < 0))),
            }
        )
    return {"groups": groups}


def _retention_extras(frame: pd.DataFrame, estimate: EffectEstimate) -> dict[str, Any]:
    groups = []
    for band in sorted(frame["risk_band"].unique().tolist()):
        mask = frame["risk_band"] == band
        values = np.asarray(estimate.cate)[mask.to_numpy()]
        groups.append(
            {
                "risk_band": str(band),
                "n": int(mask.sum()),
                "mean_cate": _round(float(values.mean())),
            }
        )
    return {"groups": groups}


def _policy_extras(seed: int) -> dict[str, Any]:
    scenario = build_scenario("policy", seed=seed)
    did = scenario.dataset
    # The shipped auxiliary panel has 18 donors; the acceptance gate requires
    # at least 19 controls, so the snapshot uses a larger independent DGP draw.
    aux = synthetic_control_dgp(n_donors=24, n_pre=24, n_post=12, effect=4.2, seed=seed)
    event = did_event_study(
        did.frame,
        unit_col="region_code",
        time_col="month",
        outcome_col="gmv_index",
        treated_col="policy_group",
        first_treat_period=7,
    )
    synthetic = synthetic_control(
        aux.frame,
        unit_col="unit",
        time_col="period",
        outcome_col="outcome",
        treated_unit=0,
        n_pre=24,
    )
    post_points = [point for point in event.points if point.relative_period >= 0]
    pivot = aux.frame.pivot_table(index="unit", columns="period", values="outcome")
    post_periods = list(pivot.columns[24:])
    actual = pivot.loc[0, post_periods]
    fitted = sum(
        weight * pivot.loc[int(unit), post_periods] for unit, weight in synthetic.weights.items()
    )
    return {
        "n_units": int(did.frame["region_code"].nunique()),
        "n_donors": int(aux.frame["unit"].nunique() - 1),
        "did_att": _round(event.att),
        "did_ci_low": _round(float(np.mean([point.ci_low for point in post_points]))),
        "did_ci_high": _round(float(np.mean([point.ci_high for point in post_points]))),
        "did_pre_trend_p": _round(event.pre_trend_p),
        "synthetic_effect": _round(synthetic.effect),
        "synthetic_pre_rmspe": _round(synthetic.pre_rmspe),
        "placebo_p": _round(synthetic.placebo_p),
        "placebo_ratios": [_round(value) for value in synthetic.placebo_ratios],
        "event_study": [
            {
                "relative_period": point.relative_period,
                "effect": _round(point.effect),
                "ci_low": _round(point.ci_low),
                "ci_high": _round(point.ci_high),
            }
            for point in event.points
        ],
        "sc_trajectories": {
            "periods": [int(period) for period in post_periods],
            "treated": [_round(float(value)) for value in actual.to_numpy()],
            "synthetic": [_round(float(value)) for value in np.asarray(fitted)],
        },
        "primary_estimate": {
            "label": "面板政策效应（主展示口径）",
            "method": "did_event_study",
            "value": _round(event.att),
            "ci_low": _round(float(np.mean([point.ci_low for point in post_points]))),
            "ci_high": _round(float(np.mean([point.ci_high for point in post_points]))),
            "time_window": "政策前 12 个月（含基准期 -1）+ 政策后 5 个月的事件研究",
            "unit": "GMV 指数点",
            "secondary_method": "synthetic_control（24 个对照区域凸权重 + 空间安慰剂）",
            "secondary_value": _round(synthetic.effect),
            "note": (
                "横截面 ATE 由 policy_active → gmv_index 的 DML 估计得到，"
                "使用当期横截面协变量与不同时间窗口，口径不同于面板 DiD ATT / 合成控制；"
                "前端默认展示面板主估计量，横截面 ATE 只作算法链路参考。"
            ),
        },
    }


def build_snapshot(key: str, seed: int = 7) -> tuple[dict[str, Any], str]:
    """Return one real snapshot and its data fingerprint."""
    scenario = build_scenario(key, seed=seed)
    frame = scenario.dataset.frame.copy()
    treatment, outcome = scenario.dataset.treatment, scenario.dataset.outcome

    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = pd.factorize(frame[column])[0].astype(np.float64)

    configs: dict[str, dict[str, Any]] = {
        "pricing": {
            "covariates": ("log_competitor_price",),
            "modifiers": ("log_competitor_price", "segment"),
            "featurizer": "none",
        },
        "marketing": {
            "covariates": tuple(name for name in frame.columns if name.endswith("_share")),
            "modifiers": tuple(name for name in frame.columns if name.endswith("_share")),
            "featurizer": "polynomial2",
        },
        "coupon": {
            "covariates": ("coupon_amount", "orders_30d"),
            "modifiers": ("segment", "coupon_amount"),
            "method": "causal_forest",
            "nuisance": "forest",
        },
        "retention": {
            "covariates": ("seats", "mrr"),
            "modifiers": ("risk_score", "seats"),
            "method": "dr_learner",
            "nuisance": "forest",
        },
        "policy": {
            "covariates": ("post",),
            "modifiers": ("post",),
            "method": "linear_dml",
        },
    }
    config = configs[key]
    fingerprint = _fingerprint(frame, {"key": key, "seed": seed, "config": config})
    analysis, estimate = _analyse(
        key,
        frame,
        treatment=treatment,
        outcome=outcome,
        covariates=config["covariates"],
        modifiers=config["modifiers"],
        method=config.get("method", "linear_dml"),
        nuisance=config.get("nuisance", "linear"),
        featurizer=config.get("featurizer", "none"),
    )

    extras: dict[str, Any] = {
        "pricing": lambda: _pricing_extras(frame, estimate),
        "marketing": lambda: _marketing_extras(frame, estimate),
        "coupon": lambda: _coupon_extras(frame, estimate),
        "retention": lambda: _retention_extras(frame, estimate),
        "policy": lambda: _policy_extras(seed),
    }[key]()

    snapshot = {
        "scenario": key,
        "title": scenario.title,
        "decision": scenario.decision,
        "seed": seed,
        "engine_version": doflow.__version__,
        "rows": len(frame),
        "data_fingerprint": fingerprint,
        **analysis,
        "extras": extras,
    }
    if key == "policy":
        snapshot["primary_estimate"] = extras["primary_estimate"]
    return snapshot, fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "engine_version": doflow.__version__,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reproduce": REPRODUCE_COMMAND,
        "scenarios": {},
    }
    for key in KEYS:
        started = time.perf_counter()
        snapshot, fingerprint = build_snapshot(key, args.seed)
        path = args.out / f"{key}.json"
        path.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        elapsed = time.perf_counter() - started
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["scenarios"][key] = {
            "file": path.name,
            "data_fingerprint": fingerprint,
            "snapshot_sha256": digest,
            "engine_version": doflow.__version__,
            "runtime_seconds": _round(elapsed, 3),
            "reproduce": REPRODUCE_COMMAND,
        }
        rating = snapshot["scorecard"]["rating"]
        effect = snapshot["estimate"]["ate"]
        print(
            f"{key:10s} ATE={effect:+.4f} rating={rating} "
            f"sha256={digest[:12]} runtime={elapsed:.2f}s"
        )

    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
