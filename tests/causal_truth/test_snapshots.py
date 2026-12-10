"""Snapshot generator idempotency, SHA-256 integrity and business-shape gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.build_sandbox_snapshots import DEFAULT_OUTPUT, build_snapshot

SCENARIOS = ("pricing", "marketing", "coupon", "retention", "policy")


def test_snapshots_are_deterministic_for_a_fixed_seed() -> None:
    for key in ("pricing", "marketing"):
        first, fingerprint = build_snapshot(key, seed=7)
        second, second_fingerprint = build_snapshot(key, seed=7)
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
        assert fingerprint == second_fingerprint
        assert len(fingerprint) == 64


def test_manifest_sha256_matches_every_committed_snapshot() -> None:
    manifest = json.loads((DEFAULT_OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["scenarios"]) == set(SCENARIOS)
    assert manifest["reproduce"] == "uv run python scripts/build_sandbox_snapshots.py"

    for key in SCENARIOS:
        path: Path = DEFAULT_OUTPUT / f"{key}.json"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entry = manifest["scenarios"][key]
        assert digest == entry["snapshot_sha256"]
        assert len(entry["data_fingerprint"]) == 64
        assert entry["runtime_seconds"] > 0
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        assert snapshot["data_fingerprint"] == entry["data_fingerprint"]
        assert snapshot["engine_version"] == entry["engine_version"]


def test_business_curves_are_genuinely_nonlinear_and_segmented() -> None:
    pricing = json.loads((DEFAULT_OUTPUT / "pricing.json").read_text(encoding="utf-8"))["extras"]
    prices = [point["price"] for point in pricing["curve"]]
    assert pricing["optimal_price"] > prices[0]
    assert pricing["optimal_price"] < prices[-1]  # interior profit optimum

    marketing = json.loads((DEFAULT_OUTPUT / "marketing.json").read_text(encoding="utf-8"))[
        "extras"
    ]
    assert marketing["diminishing_returns"] is True
    effects = [point["effect"] for point in marketing["curve"]]
    assert effects[-1] > effects[0]

    coupon = json.loads((DEFAULT_OUTPUT / "coupon.json").read_text(encoding="utf-8"))["extras"]
    means = [group["mean_cate"] for group in coupon["groups"]]
    assert max(means) > 2.0 * min(means)
    assert any(group["negative_share"] > 0.5 for group in coupon["groups"])


def test_policy_snapshot_has_enough_donors_and_significant_placebo() -> None:
    snapshot = json.loads((DEFAULT_OUTPUT / "policy.json").read_text(encoding="utf-8"))
    policy = snapshot["extras"]
    assert policy["n_donors"] >= 19
    assert policy["n_units"] >= 20
    assert 0 < policy["placebo_p"] <= 0.05
    assert abs(policy["synthetic_effect"] - 4.2) < 0.6

    primary = snapshot["primary_estimate"]
    assert primary["method"] == "did_event_study"
    assert primary["value"] == policy["did_att"]
    assert primary["ci_low"] < primary["value"] < primary["ci_high"]
    assert "横截面 ATE" in primary["note"]
    assert primary["secondary_value"] == policy["synthetic_effect"]
