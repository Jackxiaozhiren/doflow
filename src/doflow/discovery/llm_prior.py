"""Auditable domain priors extracted by an LLM under a strict Pydantic schema.

Every constraint must carry a human-readable ``rationale``. In offline mode no
model is contacted at all and an explicitly empty prior is returned, which keeps
the statistical pipeline fully functional without any paid or external resource.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any, Final

from pydantic import BaseModel, Field, ValidationError, model_validator

from doflow.llm.client import LLMClient

MAX_BUSINESS_NOTE_CHARS: Final[int] = 4000


class PriorExtractionError(ValueError):
    """Raised when a model returns a prior that violates the schema or vocabulary."""


class EdgeConstraint(BaseModel):
    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    rationale: str = Field(min_length=8, description="人类可读的约束依据，禁止空理由")


class TierConstraint(BaseModel):
    node: str = Field(min_length=1)
    tier: int = Field(ge=0, description="时间层级，0 为最早")
    rationale: str = Field(min_length=8)


class DomainPrior(BaseModel):
    temporal_tiers: list[TierConstraint] = Field(default_factory=list)
    forbidden_edges: list[EdgeConstraint] = Field(default_factory=list)
    required_edges: list[EdgeConstraint] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def check_internal_consistency(self) -> DomainPrior:
        for edge in (*self.forbidden_edges, *self.required_edges):
            if edge.source == edge.target:
                raise ValueError(f"self-loop is not allowed: {edge.source} -> {edge.target}")

        forbidden = {(edge.source, edge.target) for edge in self.forbidden_edges}
        required = {(edge.source, edge.target) for edge in self.required_edges}
        overlap = forbidden & required
        if overlap:
            raise ValueError(f"edge is both forbidden and required: {sorted(overlap)}")

        tiers = {item.node: item.tier for item in self.temporal_tiers}
        for edge in self.required_edges:
            if (
                edge.source in tiers
                and edge.target in tiers
                and tiers[edge.source] > tiers[edge.target]
            ):
                raise ValueError(
                    f"required edge {edge.source} -> {edge.target} violates temporal tiers"
                )
        return self

    def validate_nodes(self, nodes: Iterable[str]) -> DomainPrior:
        """Reject priors that mention fields absent from the analysed table."""
        allowed = set(nodes)
        known = {item.node for item in self.temporal_tiers}
        known.update(edge.source for edge in self.forbidden_edges)
        known.update(edge.target for edge in self.forbidden_edges)
        known.update(edge.source for edge in self.required_edges)
        known.update(edge.target for edge in self.required_edges)
        unknown = sorted(known - allowed)
        if unknown:
            raise PriorExtractionError(f"prior mentions unknown columns: {unknown}")
        return self

    def tier_of(self, node: str) -> int | None:
        for item in self.temporal_tiers:
            if item.node == node:
                return item.tier
        return None

    def is_forbidden(self, source: str, target: str) -> bool:
        return any(edge.source == source and edge.target == target for edge in self.forbidden_edges)


def build_prior_prompt(
    columns: Iterable[str],
    sample_summary: dict[str, str],
    business_note: str = "",
) -> str:
    """Deterministic prompt construction; no model output is embedded here."""
    column_list = list(columns)
    note = business_note[:MAX_BUSINESS_NOTE_CHARS]
    schema: dict[str, Any] = {
        "temporal_tiers": [{"node": "column", "tier": 0, "rationale": "至少 8 个字符"}],
        "forbidden_edges": [{"source": "column", "target": "column", "rationale": "至少 8 个字符"}],
        "required_edges": [{"source": "column", "target": "column", "rationale": "至少 8 个字符"}],
        "notes": "总体说明",
    }
    return (
        "你是因果推断领域的审计员。仅依据字段名、统计摘要与业务说明，输出领域先验约束。\n"
        f"可用字段（不得引入其他字段）：{json.dumps(column_list, ensure_ascii=False)}\n"
        f"字段摘要：{json.dumps(sample_summary, ensure_ascii=False, default=str)}\n"
        f"业务说明：{note}\n"
        "规则：temporal_tiers 中数字越小越早；禁止从高 tier 指向低 tier 的边；"
        "required_edges 与 forbidden_edges 不得冲突；每条约束必须给出简明 rationale。\n"
        "只返回如下结构的 JSON 对象，不要附加解释文字：\n" + json.dumps(schema, ensure_ascii=False)
    )


def extract_prior(
    columns: Iterable[str],
    sample_summary: dict[str, str],
    client: LLMClient,
    business_note: str = "",
) -> DomainPrior:
    """Extract a validated prior, or return an empty one in offline mode."""
    column_list = list(columns)
    if not client.available:
        return DomainPrior(notes="纯统计离线模式：未调用任何 LLM，先验约束为空。")

    prompt = build_prior_prompt(column_list, sample_summary, business_note)
    payload = client.complete_json(prompt)
    try:
        prior = DomainPrior.model_validate(payload)
    except ValidationError as exc:
        raise PriorExtractionError(f"LLM prior violates schema: {exc}") from exc
    return prior.validate_nodes(column_list)
