"""LLM adapter and domain-prior schema: offline-first, strict, auditable."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from doflow.discovery.llm_prior import (
    DomainPrior,
    EdgeConstraint,
    PriorExtractionError,
    TierConstraint,
    build_prior_prompt,
    extract_prior,
)
from doflow.llm.client import (
    LLMClient,
    LLMConfig,
    LLMError,
    extract_json,
    parse_completion,
)


def test_offline_mode_returns_explicitly_empty_prior() -> None:
    client = LLMClient(LLMConfig(provider="none"))
    assert not client.available
    prior = extract_prior(["ad_spend", "conversions"], {}, client)
    assert prior.forbidden_edges == []
    assert prior.required_edges == []
    assert "未调用任何 LLM" in prior.notes


def test_missing_model_disables_even_configured_provider() -> None:
    config = LLMConfig(provider="openai", model="", api_key="secret")
    assert not config.available
    with pytest.raises(LLMError, match="not configured"):
        LLMClient(config).complete("prompt")


def test_api_key_is_hidden_from_repr() -> None:
    config = LLMConfig(provider="openai", model="gpt-x", api_key="TOP_SECRET_KEY")
    assert "TOP_SECRET_KEY" not in repr(config)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"response": "ollama-text"}, "ollama-text"),
        ({"choices": [{"message": {"content": "openai-text"}}]}, "openai-text"),
        ({"content": [{"text": "anthropic-text"}]}, "anthropic-text"),
        (
            {"candidates": [{"content": {"parts": [{"text": "gemini-text"}]}}]},
            "gemini-text",
        ),
    ],
)
def test_each_provider_payload_is_parsed(payload: dict, expected: str) -> None:
    provider = {
        "ollama-text": "ollama",
        "openai-text": "openai",
        "anthropic-text": "anthropic",
        "gemini-text": "gemini",
    }[expected]
    assert parse_completion(provider, payload) == expected  # type: ignore[arg-type]


def test_malformed_payload_raises_llm_error() -> None:
    with pytest.raises(LLMError, match="unexpected openai response shape"):
        parse_completion("openai", {"choices": []})


def test_json_extraction_tolerates_markdown_fence() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_json_extraction_rejects_non_object() -> None:
    with pytest.raises(LLMError, match="JSON object"):
        extract_json("plain text")


def test_request_builders_do_not_depend_on_network() -> None:
    ollama = LLMClient(LLMConfig(provider="ollama", model="llama3"))._build_request("p")
    assert ollama[0].endswith("/api/generate")
    assert ollama[1]["format"] == "json"

    openai = LLMClient(LLMConfig(provider="openai", model="m", api_key="k"))._build_request("p")
    assert openai[2]["Authorization"] == "Bearer k"
    assert openai[1]["response_format"]["type"] == "json_object"

    anthropic = LLMClient(LLMConfig(provider="anthropic", model="m", api_key="k"))._build_request(
        "p"
    )
    assert anthropic[2]["x-api-key"] == "k"

    gemini = LLMClient(LLMConfig(provider="gemini", model="m", api_key="k"))._build_request("p")
    assert "key=k" in gemini[0]


def test_env_aliases_and_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOFLOW_LLM_PROVIDER", "offline")
    assert LLMConfig.from_env().provider == "none"
    monkeypatch.setenv("DOFLOW_LLM_PROVIDER", "bogus")
    with pytest.raises(LLMError, match="DOFLOW_LLM_PROVIDER"):
        LLMConfig.from_env()
    monkeypatch.setenv("DOFLOW_LLM_PROVIDER", "none")
    monkeypatch.setenv("DOFLOW_LLM_TIMEOUT", "not-a-number")
    with pytest.raises(LLMError, match="DOFLOW_LLM_TIMEOUT"):
        LLMConfig.from_env()


def test_prompt_lists_columns_and_business_note() -> None:
    prompt = build_prior_prompt(["price", "units"], {"price": "continuous"}, "周五促销")
    assert "price" in prompt and "units" in prompt
    assert "周五促销" in prompt
    assert "temporal_tiers" in prompt


def test_schema_requires_substantive_rationale() -> None:
    with pytest.raises(ValidationError):
        EdgeConstraint(source="a", target="b", rationale="x")


def test_schema_rejects_self_loop_and_conflicting_edges() -> None:
    with pytest.raises(ValidationError, match="self-loop"):
        DomainPrior(
            required_edges=[
                EdgeConstraint(source="a", target="a", rationale="这是充分有效的理由文本")
            ]
        )
    with pytest.raises(ValidationError, match="both forbidden and required"):
        DomainPrior(
            forbidden_edges=[
                EdgeConstraint(source="a", target="b", rationale="这是充分有效的理由文本")
            ],
            required_edges=[
                EdgeConstraint(source="a", target="b", rationale="这是充分有效的理由文本")
            ],
        )


def test_schema_rejects_required_edge_that_reverses_tiers() -> None:
    with pytest.raises(ValidationError, match="violates temporal tiers"):
        DomainPrior(
            temporal_tiers=[
                TierConstraint(node="outcome", tier=2, rationale="结果指标在整条链路中发生最晚"),
                TierConstraint(
                    node="price", tier=1, rationale="价格该变量在时间上明确先于结果变量"
                ),
            ],
            required_edges=[
                EdgeConstraint(
                    source="outcome", target="price", rationale="该边方向明显违反时间层级"
                )
            ],
        )


def test_prior_rejects_unknown_columns() -> None:
    prior = DomainPrior(
        forbidden_edges=[
            EdgeConstraint(source="ghost", target="price", rationale="该字段在真实数据表中并不存在")
        ]
    )
    with pytest.raises(PriorExtractionError, match="unknown columns"):
        prior.validate_nodes(["price", "units"])


def test_prior_lookup_helpers() -> None:
    prior = DomainPrior(
        temporal_tiers=[
            TierConstraint(node="price", tier=1, rationale="该变量在时间上明确先于结果变量")
        ],
        forbidden_edges=[
            EdgeConstraint(source="units", target="price", rationale="结果指标反向影响投入并不合理")
        ],
    )
    assert prior.tier_of("price") == 1
    assert prior.tier_of("missing") is None
    assert prior.is_forbidden("units", "price")
    assert not prior.is_forbidden("price", "units")


class StubClient(LLMClient):
    """Deterministic in-process stub; never performs a network request."""

    def __init__(self, payload: dict) -> None:
        super().__init__(LLMConfig(provider="openai", model="stub", api_key="k"))
        self.payload = payload

    @property
    def available(self) -> bool:
        return True

    def complete_json(self, prompt: str) -> dict:
        return self.payload


def test_extract_prior_validates_model_output() -> None:
    client = StubClient(
        {
            "temporal_tiers": [{"node": "price", "tier": 0, "rationale": "价格决策发生在结果之前"}],
            "forbidden_edges": [],
            "required_edges": [
                {"source": "price", "target": "units", "rationale": "定价直接影响销量"}
            ],
            "notes": "",
        }
    )
    prior = extract_prior(["price", "units"], {}, client)
    assert (prior.required_edges[0].source, prior.required_edges[0].target) == ("price", "units")


def test_extract_prior_rejects_schema_violation() -> None:
    client = StubClient(
        {"required_edges": [{"source": "price", "target": "units", "rationale": "x"}]}
    )
    with pytest.raises(PriorExtractionError, match="violates schema"):
        extract_prior(["price", "units"], {}, client)


def test_llm_client_completes_json_with_stubbed_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(self, url, json, headers):  # type: ignore[no-untyped-def]
        return httpx.Response(
            200,
            json={"response": '{"ok": true}'},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    client = LLMClient(LLMConfig(provider="ollama", model="stub"))
    assert client.complete_json("prompt") == {"ok": True}


def test_llm_client_masks_transport_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(self, url, json, headers):  # type: ignore[no-untyped-def]
        raise httpx.ConnectError("secret-bearing URL")

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    client = LLMClient(LLMConfig(provider="openai", model="stub", api_key="secret"))
    with pytest.raises(LLMError, match="request failed") as exc:
        client.complete("prompt")
    assert "secret" not in str(exc.value)
