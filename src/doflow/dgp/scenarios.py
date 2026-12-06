"""Five business scenarios built on the analytic-truth DGP primitives.

Each scenario pairs a realistically shaped table with the structural truth that
generated it, so downstream engines (discovery, identification, refutation) and the
static sandbox can be validated against known ATE/CATE instead of self-referential
estimates.

Conventions:

* column names are English ``snake_case``; display labels live in the ``*_label`` fields;
* ``dataset.ate`` / ``dataset.cate`` are population truths, not fits;
* derived business columns (revenue, margin) are computed from the same structural
  equations and are never used as estimands.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from doflow.dgp.synthetic import (
    DEFAULT_SEED,
    SyntheticDataset,
    hidden_confounding,
    panel_did,
    synthetic_control,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Scenario:
    """A self-contained business case with its ground truth."""

    key: str
    title: str
    premise: str
    decision: str
    dataset: SyntheticDataset
    treatment_label: str
    treatment_unit: str
    outcome_label: str
    outcome_unit: str
    currency: str = "CNY"
    aux_dataset: SyntheticDataset | None = None

    @property
    def n_rows(self) -> int:
        return self.dataset.n_rows


@dataclass(frozen=True, slots=True)
class ScenarioSummary:
    key: str
    title: str
    premise: str
    decision: str
    n_rows: int
    ate: float
    outcome_unit: str


def _hill_saturation(
    spend: FloatArray, half_saturation: float, shape: float, ceiling: float
) -> FloatArray:
    """Hill / Michaelis-Menten style diminishing returns, vectorised over spend."""
    clipped = np.clip(spend, 0.0, None)
    powered = np.power(clipped, shape)
    denominator = np.power(half_saturation, shape) + powered
    return cast(FloatArray, ceiling * powered / denominator)


def _hill_marginal(
    spend: FloatArray, half_saturation: float, shape: float, ceiling: float
) -> FloatArray:
    """Analytic derivative of :func:`_hill_saturation` with respect to spend."""
    clipped = np.clip(spend, 1e-9, None)
    powered = np.power(clipped, shape)
    half = np.power(half_saturation, shape)
    derivative = ceiling * shape * half * np.power(clipped, shape - 1.0) / np.square(half + powered)
    return cast(FloatArray, derivative)


def _segment_codes(rng: np.random.Generator, n: int, probs: tuple[float, ...]) -> np.ndarray:
    return rng.choice(len(probs), size=n, p=np.asarray(probs, dtype=np.float64))


# --------------------------------------------------------------------------------------
# Scenario 1: e-commerce dynamic pricing
# --------------------------------------------------------------------------------------


def pricing_elasticity(*, n: int = 9000, seed: int = DEFAULT_SEED) -> Scenario:
    """Own price elasticity differs by segment; competitor price confounds both sides.

    Structural equation::

        log_units = 6.0 + 0.5 * log_competitor - e[segment] * log_price + eps

    ``e`` is the segment elasticity, so the true per-row CATE of a 1% price rise on
    ``log_units`` is ``-e[segment]`` and ``ATE = -E[e]``.
    """
    rng = np.random.default_rng(seed)

    segments = _segment_codes(rng, n, (0.3, 0.5, 0.2))
    elasticity = np.choose(segments, [2.4, 1.6, 0.9]).astype(np.float64)
    segment_label = np.choose(segments, ["price_sensitive", "mainstream", "loyal"]).astype(object)

    log_competitor = rng.normal(scale=0.12, size=n)
    log_price = 0.6 * log_competitor + 0.04 * segments + rng.normal(scale=0.06, size=n)
    log_units = 6.0 + 0.5 * log_competitor - elasticity * log_price + rng.normal(scale=0.18, size=n)

    price_index = np.exp(log_price)
    unit_cost = 0.55 * price_index
    units = np.exp(log_units)
    gross_margin = (price_index - unit_cost) * units

    frame = pd.DataFrame(
        {
            "segment": segment_label,
            "log_competitor_price": log_competitor,
            "log_price": log_price,
            "price_index": price_index,
            "units_sold": units,
            "gross_margin": gross_margin,
            "log_units": log_units,
        }
    )
    dataset = SyntheticDataset(
        frame=frame,
        treatment="log_price",
        outcome="log_units",
        covariates=("log_competitor_price", "segment"),
        true_edges=(
            ("log_competitor_price", "log_price"),
            ("segment", "log_price"),
            ("log_price", "log_units"),
            ("log_competitor_price", "log_units"),
            ("segment", "log_units"),
        ),
        ate=float(-elasticity.mean()),
        cate=-elasticity,
        meta={
            "design": "pricing_elasticity",
            "seed": seed,
            "n": n,
            "elasticity_by_segment": {"price_sensitive": 2.4, "mainstream": 1.6, "loyal": 0.9},
        },
    )
    return Scenario(
        key="pricing",
        title="电商动态定价",
        premise="三条价格带用户的弹性不同，竞品价格同时影响本店定价与销量。",
        decision="若整体提价 3%，GMV 与毛利如何变化，哪些用户群应保持原价？",
        dataset=dataset,
        treatment_label="价格指数（对数）",
        treatment_unit="log(price)",
        outcome_label="销量（对数）",
        outcome_unit="log(units)",
    )


# --------------------------------------------------------------------------------------
# Scenario 2: multi-channel marketing budget
# --------------------------------------------------------------------------------------


def marketing_mix(*, n: int = 7500, seed: int = DEFAULT_SEED) -> Scenario:
    """Four channels with Hill saturation; budget level is the treatment.

    Marginal conversions per extra yuan are analytic derivatives of the Hill curves,
    evaluated at each row's own spend mix, which makes the CATE definition exact.
    """
    rng = np.random.default_rng(seed)

    total_budget = np.exp(rng.normal(loc=10.2, scale=0.45, size=n))
    shares = rng.dirichlet(np.array([2.0, 1.5, 1.2, 0.8]), size=n)
    spend = shares * total_budget[:, None]

    ceilings = np.array([420.0, 260.0, 180.0, 120.0])
    half_saturation = np.array([900.0, 650.0, 500.0, 380.0])
    shape = np.array([0.85, 1.05, 1.25, 0.95])

    conversions = np.zeros(n, dtype=np.float64)
    marginal = np.zeros(n, dtype=np.float64)
    for channel in range(4):
        conversions += _hill_saturation(
            spend[:, channel], half_saturation[channel], shape[channel], ceilings[channel]
        )
        marginal += shares[:, channel] * _hill_marginal(
            spend[:, channel], half_saturation[channel], shape[channel], ceilings[channel]
        )

    conversions += rng.normal(scale=1.5, size=n)
    marginal_per_kcny = marginal * 1000.0
    frame = pd.DataFrame(
        {
            "region": rng.choice(["north", "east", "south", "west"], size=n),
            "total_spend": total_budget,
            "budget_kcny": total_budget / 1000.0,
            "search_share": shares[:, 0],
            "social_share": shares[:, 1],
            "display_share": shares[:, 2],
            "affiliate_share": shares[:, 3],
            "search_spend": spend[:, 0],
            "social_spend": spend[:, 1],
            "display_spend": spend[:, 2],
            "affiliate_spend": spend[:, 3],
            "conversions": conversions,
        }
    )
    dataset = SyntheticDataset(
        frame=frame,
        treatment="budget_kcny",
        outcome="conversions",
        covariates=("search_share", "social_share", "display_share", "affiliate_share", "region"),
        true_edges=(
            ("region", "budget_kcny"),
            ("region", "conversions"),
            ("budget_kcny", "search_spend"),
            ("budget_kcny", "social_spend"),
            ("budget_kcny", "display_spend"),
            ("budget_kcny", "affiliate_spend"),
            ("budget_kcny", "conversions"),
            ("search_share", "conversions"),
            ("social_share", "conversions"),
            ("display_share", "conversions"),
            ("affiliate_share", "conversions"),
        ),
        ate=float(marginal_per_kcny.mean()),
        cate=marginal_per_kcny,
        meta={
            "design": "marketing_mix",
            "seed": seed,
            "n": n,
            "channels": ["search", "social", "display", "affiliate"],
            "saturation": {
                "ceiling": ceilings.tolist(),
                "half_saturation": half_saturation.tolist(),
                "shape": shape.tolist(),
            },
        },
    )
    return Scenario(
        key="marketing",
        title="多渠道营销预算重分配",
        premise="四个渠道均呈饱和递减，当前预算分配并非最优。",
        decision="追加 10% 预算该投给哪个渠道，跨渠道转移预算的边际增量是多少？",
        dataset=dataset,
        treatment_label="月度预算（千元）",
        treatment_unit="kCNY",
        outcome_label="增量转化数",
        outcome_unit="conversions",
    )


# --------------------------------------------------------------------------------------
# Scenario 3: coupon targeting with heterogeneous uplift
# --------------------------------------------------------------------------------------


def coupon_uplift(*, n: int = 10000, seed: int = DEFAULT_SEED) -> Scenario:
    """Coupon face value drives uplift differently per segment; loyal users cannibalise.

    ``tau_i = seg_effect[segment] * (0.4 + 0.6 * amount_norm)`` is the structural
    individual effect on per-user gross margin, negative for loyal users.
    """
    rng = np.random.default_rng(seed)

    segments = _segment_codes(rng, n, (0.35, 0.4, 0.25))
    segment_label = np.choose(segments, ["new", "at_risk", "loyal"]).astype(object)
    segment_effect = np.choose(segments, [14.0, 26.0, -3.5]).astype(np.float64)

    amount = np.round(rng.choice([5.0, 10.0, 20.0, 30.0], size=n, p=[0.3, 0.35, 0.25, 0.1]), 2)
    amount_norm = (amount - 5.0) / 25.0

    propensity = 1.0 / (1.0 + np.exp(-(-1.1 + 0.7 * segment_effect / 10.0 + 0.9 * amount_norm)))
    treatment = (rng.uniform(size=n) < propensity).astype(np.float64)

    baseline_margin = 42.0 + 6.0 * rng.normal(size=n)
    tau = segment_effect * (0.4 + 0.6 * amount_norm)
    margin = baseline_margin + tau * treatment + rng.normal(scale=4.0, size=n)

    frame = pd.DataFrame(
        {
            "segment": segment_label,
            "coupon_amount": amount,
            "coupon_issued": treatment,
            "orders_30d": rng.poisson(lam=1.4 + 0.6 * treatment, size=n),
            "gross_margin_30d": margin,
        }
    )
    dataset = SyntheticDataset(
        frame=frame,
        treatment="coupon_issued",
        outcome="gross_margin_30d",
        covariates=("segment", "coupon_amount", "orders_30d"),
        true_edges=(
            ("segment", "coupon_issued"),
            ("coupon_amount", "coupon_issued"),
            ("coupon_issued", "gross_margin_30d"),
            ("segment", "gross_margin_30d"),
            ("coupon_amount", "gross_margin_30d"),
        ),
        ate=float(tau.mean()),
        cate=tau,
        meta={
            "design": "coupon_uplift",
            "seed": seed,
            "n": n,
            "segment_effect": {"new": 14.0, "at_risk": 26.0, "loyal": -3.5},
            "cannibalised_segments": ["loyal"],
        },
    )
    return Scenario(
        key="coupon",
        title="优惠券异质性 Uplift",
        premise="同额优惠券在新客、流失边缘客与忠诚客身上的增量完全不同。",
        decision="预算固定时券面额与投放人群如何组合，才能避免对忠诚客的纯补贴？",
        dataset=dataset,
        treatment_label="是否发券",
        treatment_unit="0/1",
        outcome_label="30 天毛利",
        outcome_unit="CNY",
    )


# --------------------------------------------------------------------------------------
# Scenario 4: SaaS retention intervention
# --------------------------------------------------------------------------------------


def retention_intervention(*, n: int = 9000, seed: int = DEFAULT_SEED) -> Scenario:
    """Customer-success outreach effect on 90-day retention, by churn-risk band.

    ``P(retain) = sigmoid(logit(base_risk) + lift_i * T)`` with ``lift_i`` in log-odds;
    reported CATE is the probability-point difference for each account.
    """
    rng = np.random.default_rng(seed)

    def sigmoid(z: FloatArray) -> FloatArray:
        return 1.0 / (1.0 + np.exp(-z))

    risk_score = np.clip(rng.beta(2.2, 3.0, size=n), 0.01, 0.99)
    risk_band = np.where(risk_score > 0.55, "high", np.where(risk_score > 0.3, "mid", "low"))

    lift_logit = np.choose(
        np.where(risk_band == "high", 0, np.where(risk_band == "mid", 1, 2)),
        [0.95, 0.42, 0.08],
    ).astype(np.float64)

    propensity = sigmoid(-0.4 + 1.4 * risk_score)
    treatment = (rng.uniform(size=n) < propensity).astype(np.float64)

    base_logit = -1.2 + 3.2 * risk_score
    p_retain = sigmoid(base_logit + lift_logit * treatment)
    retained = (rng.uniform(size=n) < p_retain).astype(np.float64)

    p0 = sigmoid(base_logit)
    p1 = sigmoid(base_logit + lift_logit)
    cate = p1 - p0

    frame = pd.DataFrame(
        {
            "account_id": np.arange(100000, 100000 + n),
            "plan": rng.choice(["starter", "growth", "scale"], size=n, p=[0.45, 0.4, 0.15]),
            "seats": rng.integers(3, 240, size=n),
            "risk_score": risk_score,
            "risk_band": risk_band,
            "outreach": treatment,
            "retained_90d": retained,
            "mrr": np.round(rng.lognormal(mean=5.4, sigma=0.55, size=n), 2),
        }
    )
    dataset = SyntheticDataset(
        frame=frame,
        treatment="outreach",
        outcome="retained_90d",
        covariates=("risk_score", "plan", "seats"),
        true_edges=(
            ("risk_score", "outreach"),
            ("plan", "outreach"),
            ("seats", "outreach"),
            ("outreach", "retained_90d"),
            ("risk_score", "retained_90d"),
            ("plan", "retained_90d"),
        ),
        ate=float(cate.mean()),
        cate=cate,
        meta={
            "design": "retention_intervention",
            "seed": seed,
            "n": n,
            "lift_logit_by_band": {"high": 0.95, "mid": 0.42, "low": 0.08},
            "outcome_scale": "probability points",
        },
    )
    return Scenario(
        key="retention",
        title="SaaS 客户成功干预留存",
        premise="客户成功外呼对高流失风险客户有效，对低风险客户几乎无增量。",
        decision="有限的人力应覆盖哪个风险带，90 天留存提升几个百分点？",
        dataset=dataset,
        treatment_label="客户成功外呼",
        treatment_unit="0/1",
        outcome_label="90 天留存率",
        outcome_unit="probability",
    )


# --------------------------------------------------------------------------------------
# Scenario 5: regional policy / feature rollout
# --------------------------------------------------------------------------------------


def regional_policy(*, seed: int = DEFAULT_SEED) -> Scenario:
    """Panel DiD across 180 regions plus a synthetic-control companion for one region."""
    did = panel_did(
        n_units=180,
        n_periods=12,
        first_treat_period=7,
        treated_share=0.45,
        effect=4.2,
        seed=seed,
    )
    renamed = did.frame.rename(
        columns={
            "unit": "region_code",
            "period": "month",
            "treated_group": "policy_group",
            "treatment": "policy_active",
            "outcome": "gmv_index",
        }
    )
    did_dataset = SyntheticDataset(
        frame=renamed,
        treatment="policy_active",
        outcome="gmv_index",
        covariates=("policy_group", "post"),
        true_edges=did.true_edges,
        ate=did.ate,
        cate=did.cate,
        meta=did.meta,
    )
    donor = synthetic_control(n_donors=18, n_pre=24, n_post=12, effect=3.6, seed=seed + 1)
    donor_frame = donor.frame.rename(
        columns={"unit": "region_code", "period": "week", "outcome": "gmv_index"}
    )

    return Scenario(
        key="policy",
        title="区域新功能 / 政策上线评估",
        premise="45% 区域在第 7 个月上线新政策，其余区域为对照组；另有单区域试点可用合成控制法。",
        decision="政策带来的 GMV 指数真实增量是多少，平行趋势是否成立，单一试点能否复现？",
        dataset=did_dataset,
        treatment_label="政策生效",
        treatment_unit="0/1",
        outcome_label="GMV 指数",
        outcome_unit="index",
        aux_dataset=SyntheticDataset(
            frame=donor_frame,
            treatment=donor.treatment,
            outcome="gmv_index",
            covariates=donor.covariates,
            true_edges=donor.true_edges,
            ate=donor.ate,
            cate=donor.cate,
            meta=donor.meta,
        ),
    )


BUILDERS: Final[dict[str, Callable[..., Scenario]]] = {
    "pricing": pricing_elasticity,
    "marketing": marketing_mix,
    "coupon": coupon_uplift,
    "retention": retention_intervention,
    "policy": regional_policy,
}

SCENARIO_KEYS: Final[tuple[str, ...]] = ("pricing", "marketing", "coupon", "retention", "policy")


def build_scenario(key: str, *, seed: int = DEFAULT_SEED) -> Scenario:
    """Build one scenario by key, raising ``KeyError`` for unknown keys."""
    if key not in BUILDERS:
        raise KeyError(f"unknown scenario {key!r}; available: {', '.join(SCENARIO_KEYS)}")
    return BUILDERS[key](seed=seed)


def build_all(*, seed: int = DEFAULT_SEED) -> tuple[Scenario, ...]:
    return tuple(build_scenario(key, seed=seed) for key in SCENARIO_KEYS)


def catalog(*, seed: int = DEFAULT_SEED) -> tuple[ScenarioSummary, ...]:
    summaries = []
    for scenario in build_all(seed=seed):
        summaries.append(
            ScenarioSummary(
                key=scenario.key,
                title=scenario.title,
                premise=scenario.premise,
                decision=scenario.decision,
                n_rows=scenario.n_rows,
                ate=scenario.dataset.ate,
                outcome_unit=scenario.outcome_unit,
            )
        )
    return tuple(summaries)


def hidden_confounding_scenario(*, seed: int = DEFAULT_SEED) -> Scenario:
    """Expose the latent-confounder dataset as a scenario for the refutation demos."""
    dataset = hidden_confounding(seed=seed)
    return Scenario(
        key="hidden_confounder",
        title="未观测混淆压力测试",
        premise="存在同时驱动投放与结果的未观测因素，观测协变量只是噪声代理。",
        decision="在明显存在隐性混淆的情况下，报告的可信度评级是否应降级？",
        dataset=dataset,
        treatment_label="投放强度",
        treatment_unit="index",
        outcome_label="人均产出",
        outcome_unit="CNY",
    )
