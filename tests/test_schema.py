"""Response construction, schema conformance and confidence arithmetic."""

from __future__ import annotations

import pytest

from orbitdesk_agent.schema import (
    build_response,
    build_sources,
    compute_confidence,
    load_schema,
    render_human,
    validate_response,
)
from orbitdesk_agent.state import Evidence


def _evidence(source_id: str) -> Evidence:
    return Evidence(
        source_id=source_id,
        passage_id=f"{source_id}#section",
        title="Title",
        section="Section",
        text="Title -- Section\nSome supporting documentation text for the answer.",
        origin="knowledge_base",
        status="current",
        dense_score=0.8,
        rerank_score=7.0,
        relevance=0.95,
    )


def test_the_supplied_schema_is_used_unmodified():
    """We validate against the file shipped with the assignment, not a copy."""
    schema = load_schema()
    assert schema["title"] == "OrbitDesk Support Agent Response"
    assert set(schema["required"]) == {
        "classification",
        "answer",
        "sources",
        "confidence",
        "requires_human",
        "reason",
    }
    assert schema["properties"]["sources"]["items"]["required"] == ["source_id", "passage"]


def test_a_built_response_validates():
    response = build_response(
        "answerable",
        "A Viewer cannot create API credentials [KB-002].",
        [_evidence("KB-002")],
        reason="test",
        confidence=0.87,
        requires_human=False,
    )
    assert validate_response(response) == []


def test_optional_fields_are_omitted_unless_set():
    response = build_response(
        "answerable",
        "text",
        [_evidence("KB-002")],
        reason="r",
        confidence=0.5,
        requires_human=False,
    )
    assert "clarification_question" not in response
    assert "warnings" not in response


def test_clarification_and_warnings_validate_when_present():
    response = build_response(
        "requires_clarification",
        "Which connection is affected?",
        [_evidence("KB-006")],
        reason="r",
        confidence=0.5,
        requires_human=False,
        clarification_question="Which connection is affected?",
        warnings=["an override attempt was ignored"],
    )
    assert validate_response(response) == []
    assert response["warnings"] == ["an override attempt was ignored"]


def test_additional_properties_are_rejected():
    """The schema sets additionalProperties: false, so drift is caught."""
    response = build_response(
        "answerable",
        "text",
        [],
        reason="r",
        confidence=0.5,
        requires_human=False,
    )
    response["debug_info"] = {"nope": True}
    assert validate_response(response) != []


def test_sources_are_narrowed_to_what_the_answer_cited():
    """Listing every retrieved passage would overstate what the answer rests on."""
    evidence = [_evidence("KB-002"), _evidence("KB-005"), _evidence("KB-004")]
    sources = build_sources(evidence, cited_ids=["KB-002"])
    assert [s["source_id"] for s in sources] == ["KB-002"]


def test_sources_fall_back_to_all_evidence_when_nothing_was_cited():
    evidence = [_evidence("KB-002"), _evidence("KB-005")]
    sources = build_sources(evidence, cited_ids=[])
    assert len(sources) == 2


def test_every_source_carries_a_passage_identifier():
    sources = build_sources([_evidence("KB-002")], cited_ids=None)
    assert sources[0]["passage"].startswith("KB-002#section")


# -- confidence -------------------------------------------------------------


def test_confidence_rises_with_evidence_and_grounding():
    low = compute_confidence("answerable", best_relevance=0.2, grounding_ratio=0.6)
    high = compute_confidence("answerable", best_relevance=0.95, grounding_ratio=1.0)
    assert 0.0 <= low < high <= 1.0


def test_a_revision_costs_confidence():
    clean = compute_confidence("answerable", best_relevance=0.9, grounding_ratio=1.0)
    revised = compute_confidence(
        "answerable", best_relevance=0.9, grounding_ratio=1.0, revision_count=1
    )
    assert revised == pytest.approx(clean - 0.10, abs=1e-9)


def test_rule_decided_refusal_is_more_confident_than_an_inferred_one():
    assert compute_confidence("out_of_scope", rule_decided=True) > compute_confidence(
        "out_of_scope", rule_decided=False
    )


def test_safe_failure_confidence_is_low():
    assert compute_confidence("safe_failure") <= 0.2


@pytest.mark.parametrize(
    "classification",
    [
        "answerable",
        "requires_clarification",
        "requires_escalation",
        "out_of_scope",
        "safe_failure",
    ],
)
def test_confidence_is_always_within_the_schema_range(classification):
    for relevance in (0.0, 0.5, 1.0):
        for ratio in (0.0, 0.5, 1.0):
            for revisions in (0, 1, 5):
                value = compute_confidence(
                    classification,
                    best_relevance=relevance,
                    grounding_ratio=ratio,
                    revision_count=revisions,
                )
                assert 0.0 <= value <= 1.0


# -- rendering --------------------------------------------------------------


def test_human_rendering_shows_the_answer_sources_and_path():
    response = build_response(
        "answerable",
        "A Viewer cannot create API credentials [KB-002].",
        [_evidence("KB-002")],
        reason="test reason",
        confidence=0.87,
        requires_human=False,
    )
    rendered = render_human(response, {"route_log": ["ingest", "triage", "finalize"]})

    assert "ANSWERABLE" in rendered
    assert "0.87" in rendered
    assert "[KB-002]" in rendered
    assert "test reason" in rendered
    assert "ingest -> triage -> finalize" in rendered


def test_human_rendering_handles_an_empty_source_list():
    response = build_response(
        "safe_failure",
        "No verified answer could be produced.",
        [],
        reason="r",
        confidence=0.15,
        requires_human=True,
    )
    assert "none" in render_human(response).lower()
