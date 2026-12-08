"""Deterministic traffic-light decision scorecard.

The rating is a pure function of the three refutation gates and the exact
Cinelli-Hazlett robustness values; no manually assigned label is involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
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
    *,
    identifiable: bool = True,
) -> Scorecard:
    """Map identification, three refutations and RV into GREEN/YELLOW/RED."""
    if not identifiable:
        return Scorecard("RED", ("因果效应不可识别：图中不存在有效后门调整集",))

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


# ---------------------------------------------------------------------------
# Zero-external-resource decision briefs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DecisionBrief:
    """Everything needed to render a self-contained decision report."""

    scenario: str
    decision: str
    graph_edges: tuple[tuple[str, str, str], ...]
    treatment: str
    outcome: str
    method: str
    ate: float
    ci_low: float
    ci_high: float
    doses: tuple[tuple[float, float, float, float], ...]
    refutations: tuple[RefutationResult, ...]
    robustness: RobustnessValues
    scorecard: Scorecard
    notes: str = ""


def render_markdown(brief: DecisionBrief) -> str:
    """Render a decision brief as portable Markdown."""
    lines = [
        f"# DoFlow 决策简报 · {brief.scenario}",
        "",
        f"**结论：{brief.scorecard.rating}** — {brief.decision}",
        "",
        "## 因果图",
        "",
    ]
    lines.extend(
        f"- `{source} → {target}`（{provenance}）"
        for source, target, provenance in brief.graph_edges
    )
    lines += [
        "",
        "## 效应估计",
        "",
        f"- 干预：{brief.treatment}；结果：{brief.outcome}；估计量：{brief.method}",
        f"- ATE = **{brief.ate:+.4f}**，95% CI = [{brief.ci_low:+.4f}, {brief.ci_high:+.4f}]",
        "",
        "## What-If 剂量-响应",
        "",
        "| 剂量 | 效应 | 95% CI 下界 | 95% CI 上界 |",
        "| --- | --- | --- | --- |",
    ]
    lines.extend(
        f"| {dose:.4f} | {effect:+.4f} | {low:+.4f} | {high:+.4f} |"
        for dose, effect, low, high in brief.doses
    )
    lines += [
        "",
        "## 反驳门禁",
        "",
        "| 门禁 | 通过 | 统计量 | 阈值 | 详情 |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines.extend(
        f"| {gate.name} | {'是' if gate.passed else '否'} | {gate.statistic:.4f} | "
        f"{gate.threshold:.4f} | {gate.detail} |"
        for gate in brief.refutations
    )
    lines += [
        "",
        "## Cinelli-Hazlett 敏感性",
        "",
        f"- RV_q = {brief.robustness.rv_q:.4f}",
        f"- RV_q,alpha = {brief.robustness.rv_q_alpha:.4f}（alpha={brief.robustness.alpha:.2f}）",
        "",
        "## 评级依据",
        "",
    ]
    lines.extend(f"- {reason}" for reason in brief.scorecard.reasons)
    if brief.notes:
        lines += ["", "## 备注", "", brief.notes]
    lines.append("")
    return "\n".join(lines)


def render_html(brief: DecisionBrief) -> str:
    """Render a single-file HTML brief with no CDN, script or external asset."""
    rating = brief.scorecard.rating
    css = (
        "body{font-family:system-ui,-apple-system,'PingFang SC',sans-serif;"
        "margin:0;padding:32px;background:#f6f7f9;color:#0d1117;line-height:1.6}"
        "main{max-width:860px;margin:0 auto;background:#fff;padding:32px;"
        "border:1px solid #e3e7ec;border-radius:12px}"
        "h1{font-size:24px;margin:0 0 8px}h2{font-size:16px;margin-top:28px;"
        "border-bottom:1px solid #e3e7ec;padding-bottom:6px}"
        "table{border-collapse:collapse;width:100%;font-size:14px}"
        "th,td{border:1px solid #e3e7ec;padding:7px 10px;text-align:left}"
        "th{background:#f2f4f7}.tag{display:inline-block;padding:4px 10px;"
        "border-radius:6px;font-weight:600;color:#fff}"
        ".GREEN{background:#1a7f37}.YELLOW{background:#9a6700}.RED{background:#b42318}"
        "code{background:#f2f4f7;padding:2px 5px;border-radius:4px}"
    )
    esc = escape
    parts = [
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>DoFlow · {esc(brief.scenario)}</title>",
        f"<style>{css}</style></head><body><main>",
        f"<h1>DoFlow 决策简报 · {esc(brief.scenario)}</h1>",
        f'<p><span class="tag {rating}">{rating}</span> {esc(brief.decision)}</p>',
        "<h2>因果图</h2><ul>",
    ]
    parts.extend(
        f"<li><code>{esc(source)} → {esc(target)}</code>（{esc(provenance)}）</li>"
        for source, target, provenance in brief.graph_edges
    )
    parts += [
        "</ul><h2>效应估计</h2>",
        f"<p>干预 {esc(brief.treatment)} → 结果 {esc(brief.outcome)}；"
        f"估计量 {esc(brief.method)}<br>ATE <strong>{brief.ate:+.4f}</strong>，"
        f"95% CI [{brief.ci_low:+.4f}, {brief.ci_high:+.4f}]</p>",
        "<h2>What-If 剂量-响应</h2>",
        "<table><tr><th>剂量</th><th>效应</th><th>CI 下界</th><th>CI 上界</th></tr>",
    ]
    parts.extend(
        f"<tr><td>{dose:.4f}</td><td>{effect:+.4f}</td><td>{low:+.4f}</td><td>{high:+.4f}</td></tr>"
        for dose, effect, low, high in brief.doses
    )
    parts += [
        "</table><h2>反驳门禁</h2>",
        "<table><tr><th>门禁</th><th>通过</th><th>统计量</th><th>阈值</th><th>详情</th></tr>",
    ]
    parts.extend(
        f"<tr><td>{esc(gate.name)}</td><td>{'是' if gate.passed else '否'}</td>"
        f"<td>{gate.statistic:.4f}</td><td>{gate.threshold:.4f}</td>"
        f"<td>{esc(gate.detail)}</td></tr>"
        for gate in brief.refutations
    )
    parts += [
        "</table><h2>Cinelli-Hazlett 敏感性</h2>",
        f"<p>RV_q = {brief.robustness.rv_q:.4f}；"
        f"RV_q,alpha = {brief.robustness.rv_q_alpha:.4f}"
        f"（alpha={brief.robustness.alpha:.2f}）</p>",
        "<h2>评级依据</h2><ul>",
    ]
    parts.extend(f"<li>{esc(reason)}</li>" for reason in brief.scorecard.reasons)
    if brief.notes:
        parts.append(f"<h2>备注</h2><p>{esc(brief.notes)}</p>")
    parts.append("</ul></main></body></html>")
    return "".join(parts)
