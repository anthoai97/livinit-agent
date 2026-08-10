"""Issue 02, seam A: the constrained Root Action classifier."""

from __future__ import annotations

from livinit_agent.classify import Classification, classify_request

from .scripted_model import ScriptedStructuredModel


def test_classifier_returns_the_scripted_action() -> None:
    model = ScriptedStructuredModel([Classification(action="new_design")])

    action = classify_request(model, "design a cosy reading corner", "4m x 3m, 0 instance(s)")

    assert action == "new_design"
    assert model.request_count == 1


def test_classification_schema_exposes_only_the_action() -> None:
    # The classifier selects a branch; it never selects products, places, validates,
    # or constructs operations. The schema makes that structurally impossible.
    assert set(Classification.model_fields) == {"action"}
