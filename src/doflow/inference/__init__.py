"""Package init for causal identification and estimation engines."""

from __future__ import annotations

from doflow.inference.counterfactual import DoseResponsePoint, dose_response_grid
from doflow.inference.estimators import (
    SUPPORTED_ESTIMATORS,
    EffectEstimate,
    EstimatorMethod,
    estimate_effect,
)
from doflow.inference.identification import IdentificationResult, identify_effect
from doflow.inference.panel import (
    DidResult,
    EventStudyPoint,
    SyntheticControlResult,
    did_event_study,
    synthetic_control,
)

__all__ = [
    "SUPPORTED_ESTIMATORS",
    "DidResult",
    "DoseResponsePoint",
    "EffectEstimate",
    "EstimatorMethod",
    "EventStudyPoint",
    "IdentificationResult",
    "SyntheticControlResult",
    "did_event_study",
    "dose_response_grid",
    "estimate_effect",
    "identify_effect",
    "synthetic_control",
]
