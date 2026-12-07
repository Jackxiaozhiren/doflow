"""Deterministic traffic-light decision scorecard.

The rating is a pure function of the three refutation gates and the exact
Cinelli-Hazlett robustness values; no manually assigned label is involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from doflow.refutation.gates import RefutationResult
from doflow.refutation.sensitivity import RobustnessValues

Rating = Literal["GREEN", "YELLOW", "RED"]


@dataclass(frozen=True, slots=True)
class Scorecard:
    rating: Rating
    reasons: tuple[str, ...]

    @property
    def actionable(self) -> bool:
        return self.rating == "GREEN"


def build_scorecard(
    refutations: tuple[RefutationResult, ...],
    robustness: RobustnessValues,
) -> Scorecard:
    """Map measured gates to GREEN / YELLOW / RED with explicit reasons."""
    failed = tuple(item for item in refutations if not item.passed)
    reasons: list[str] = []

    severe = any(item.statistic > 2.0 * item.threshold for item in failed)
    if severe:
        reasons.append("至少一项反驳检验的失效幅度超过阈值的 2 倍")
    if robustness.rv_q < 0.10:
        reasons.append(f"RV_q={robustness.rv_q:.3f} 过低，极弱未观测混淆即可抹去结论")
    elif robustness.rv_q_alpha < 0.03:
        reasons.append(f"RV_q,alpha={robustness.rv_q_alpha:.3f} 过低，结论不显著")
    if severe or robustness.rv_q < 0.10 or robustness.rv_q_alpha < 0.03:
        return Scorecard("RED", tuple(reasons))

    for item in failed:
        reasons.append(f"{item.name} 未通过：{item.detail}")
    if robustness.rv_q < 0.25:
        reasons.append(f"RV_q={robustness.rv_q:.3f} 偏低")
    if robustness.rv_q_alpha < 0.10:
        reasons.append(f"RV_q,alpha={robustness.rv_q_alpha:.3f} 偏低")
    if failed or robustness.rv_q < 0.25 or robustness.rv_q_alpha < 0.10:
        return Scorecard("YELLOW", tuple(reasons))

    reasons.append("三项反驳通过且 RV_q / RV_q,alpha 均达到高置信阈值")
    return Scorecard("GREEN", tuple(reasons))
