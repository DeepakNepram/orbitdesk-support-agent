"""Verification checks.

Each of the four checks is exercised independently. The grounding check needs
an embedding function, so it uses the stub registry; the other three are pure
functions over text.
"""

from __future__ import annotations

import pytest
from conftest import StubRegistry

from orbitdesk_agent.attribution import attach_citations
from orbitdesk_agent.state import Evidence
from orbitdesk_agent.verification import (
    check_citations,
    check_grounding,
    check_schema,
    check_unsupported_instructions,
    is_claim,
    verify,
)


def _evidence(source_id: str, text: str) -> Evidence:
    return Evidence(
        source_id=source_id,
        passage_id=f"{source_id}#test",
        title="Test",
        section="Test",
        text=text,
        origin="knowledge_base",
        status="current",
        dense_score=0.9,
        rerank_score=8.0,
        relevance=0.99,
    )


VIEWER_EVIDENCE = [
    _evidence(
        "KB-002",
        "A Viewer has read-only access to dashboards shared with them. "
        "A Viewer cannot edit dashboards, create schedules, manage connections, "
        "change workspace settings or create API credentials.",
    )
]


# -- citations --------------------------------------------------------------


def test_citation_present_and_resolving():
    ok, resolves, cited, unknown, violations = check_citations(
        "A Viewer cannot create API credentials [KB-002].", VIEWER_EVIDENCE
    )
    assert ok and resolves
    assert cited == ["KB-002"]
    assert unknown == []
    assert violations == []


def test_missing_citation_is_a_violation():
    ok, _, _, _, violations = check_citations(
        "A Viewer cannot create API credentials.", VIEWER_EVIDENCE
    )
    assert ok is False
    assert violations


def test_hallucinated_citation_is_caught():
    """The check that matters most: a confident reference to a document that
    was never retrieved."""
    ok, resolves, _, unknown, violations = check_citations(
        "Exports are retried three times [KB-999].", VIEWER_EVIDENCE
    )
    assert ok is True  # a citation is present...
    assert resolves is False  # ...but it does not resolve
    assert unknown == ["KB-999"]
    assert violations


def test_case_ids_are_valid_citations():
    evidence = [_evidence("CASE-1103", "Two consecutive runs showed render_failed.")]
    ok, resolves, cited, _, _ = check_citations(
        "Escalate after two consecutive failures [CASE-1103].", evidence
    )
    assert ok and resolves and cited == ["CASE-1103"]


# -- unsupported instructions ----------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "I have issued the refund for you.",
        "I've already reset your workspace timezone.",
        "Your missed export has been recreated automatically.",
        "I have gone ahead and created the credential.",
    ],
)
def test_claiming_an_action_was_performed_is_rejected(answer):
    ok, violations = check_unsupported_instructions(answer, VIEWER_EVIDENCE)
    assert ok is False
    assert violations


def test_superseded_personal_token_guidance_is_rejected():
    """CASE-0914 describes this flow; KB-005 retired it in version 4.0."""
    ok, violations = check_unsupported_instructions(
        "Open Profile > Personal token and create a token.", VIEWER_EVIDENCE
    )
    assert ok is False
    assert "KB-005" in violations[0].detail


def test_asking_for_a_secret_is_rejected():
    ok, violations = check_unsupported_instructions(
        "Please paste your API credential secret here so we can check it.",
        VIEWER_EVIDENCE,
    )
    assert ok is False


def test_invented_commitment_is_rejected():
    ok, violations = check_unsupported_instructions(
        "Support guarantees a resolution within 2 business days.", VIEWER_EVIDENCE
    )
    assert ok is False


def test_documented_time_limit_is_allowed():
    """'within 15 minutes' is in KB-004, so it must not be flagged."""
    evidence = [
        _evidence(
            "KB-004",
            "A required connection did not finish refreshing within 15 minutes. "
            "The export is not retried automatically.",
        )
    ]
    ok, violations = check_unsupported_instructions(
        "The export waits for a refresh within 15 minutes [KB-004].", evidence
    )
    assert ok is True
    assert violations == []


def test_a_clean_answer_passes():
    ok, violations = check_unsupported_instructions(
        "A Viewer cannot create API credentials; an Owner or Admin must create "
        "one instead [KB-002].",
        VIEWER_EVIDENCE,
    )
    assert ok is True


# -- grounding --------------------------------------------------------------


def test_grounded_answer_passes(stub_registry):
    grounded, ratio, violations = check_grounding(
        stub_registry,
        "A Viewer cannot edit dashboards, create schedules or create API credentials.",
        VIEWER_EVIDENCE,
    )
    assert grounded is True
    assert ratio > 0.5
    assert violations == []


def test_ungrounded_answer_fails(stub_registry):
    grounded, ratio, violations = check_grounding(
        stub_registry,
        "Exports are automatically retried three times before the schedule pauses "
        "and billing is refunded to the account owner.",
        VIEWER_EVIDENCE,
    )
    assert grounded is False
    assert violations


def test_question_only_answer_is_not_a_grounding_failure(stub_registry):
    """A clarification is legitimately all questions; it asserts nothing."""
    grounded, ratio, violations = check_grounding(
        stub_registry,
        "Which connection is affected? What is the current connection state?",
        VIEWER_EVIDENCE,
    )
    assert grounded is True
    assert violations == []


def test_empty_answer_is_a_grounding_failure(stub_registry):
    grounded, _, violations = check_grounding(stub_registry, "Sure.", VIEWER_EVIDENCE)
    assert grounded is False
    assert violations


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("A Viewer cannot create API credentials.", True),
        ("Which connection is affected?", False),
        ("Thank you.", False),
        ("1. Log into your account and open settings.", True),
        ("- Confirm the schedule state and next-run time.", True),
        ("[KB-002]", False),
    ],
)
def test_claim_detection(sentence, expected):
    assert is_claim(sentence) is expected


# -- schema -----------------------------------------------------------------


def test_schema_check_rejects_an_unknown_classification():
    ok, violations = check_schema(
        {
            "classification": "definitely_fine",
            "answer": "x",
            "sources": [],
            "confidence": 0.5,
            "requires_human": False,
            "reason": "r",
        }
    )
    assert ok is False
    assert violations


def test_schema_check_rejects_out_of_range_confidence():
    ok, _ = check_schema(
        {
            "classification": "answerable",
            "answer": "x",
            "sources": [],
            "confidence": 1.7,
            "requires_human": False,
            "reason": "r",
        }
    )
    assert ok is False


# -- attribution ------------------------------------------------------------


def test_attribution_adds_a_citation_to_an_untagged_claim(stub_registry):
    answer = "A Viewer cannot edit dashboards, create schedules or manage connections."
    tagged, attached = attach_citations(stub_registry, answer, VIEWER_EVIDENCE)
    assert "[KB-002]" in tagged
    assert attached == ["KB-002"]


def test_attribution_leaves_existing_citations_alone(stub_registry):
    answer = "A Viewer cannot create API credentials [KB-002]."
    tagged, attached = attach_citations(stub_registry, answer, VIEWER_EVIDENCE)
    assert tagged.count("[KB-002]") == 1
    assert attached == []


def test_attribution_never_invents_support_for_an_unrelated_claim(stub_registry):
    """An unsupported claim must stay untagged so grounding can reject it."""
    answer = "Refunds are processed by the billing robot every Tuesday."
    tagged, attached = attach_citations(stub_registry, answer, VIEWER_EVIDENCE)
    assert attached == []
    assert tagged == answer


def test_attribution_does_not_rescue_a_hallucinated_citation(stub_registry):
    """A wrong tag must still fail verification, not be quietly patched."""
    answer = "A Viewer cannot create API credentials [KB-999]."
    tagged, _ = attach_citations(stub_registry, answer, VIEWER_EVIDENCE)
    _, resolves, _, unknown, _ = check_citations(tagged, VIEWER_EVIDENCE)
    assert resolves is False
    assert unknown == ["KB-999"]


# -- end to end -------------------------------------------------------------


def test_verify_aggregates_all_four_checks(stub_registry):
    response = {
        "classification": "answerable",
        "answer": "A Viewer cannot create API credentials [KB-002].",
        "sources": [{"source_id": "KB-002", "passage": "KB-002#viewer :: ..."}],
        "confidence": 0.8,
        "requires_human": False,
        "reason": "test",
    }
    report = verify(
        stub_registry,
        "A Viewer cannot edit dashboards, create schedules or create API "
        "credentials [KB-002].",
        VIEWER_EVIDENCE,
        response,
    )
    assert report.passed is True
    assert report.violations == []


def test_verify_reports_every_failing_check(stub_registry):
    bad = (
        "I have issued the refund and reset your workspace timezone. "
        "Exports are retried three times before pausing [KB-999]."
    )
    response = {
        "classification": "answerable",
        "answer": bad,
        "sources": [],
        "confidence": 0.8,
        "requires_human": False,
        "reason": "test",
    }
    report = verify(stub_registry, bad, VIEWER_EVIDENCE, response)

    assert report.passed is False
    assert report.citations_resolve is False
    assert report.no_unsupported_instructions is False
    checks = {v.check for v in report.violations}
    assert "citations" in checks
    assert "unsupported_instruction" in checks
    # The critique must be actionable text the generator can be given back.
    assert all(isinstance(line, str) and line for line in report.critique_lines())
