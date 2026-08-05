"""Corpus loading and retrieval behaviour."""

from __future__ import annotations

from conftest import StubRegistry

from orbitdesk_agent import config
from orbitdesk_agent.corpus import (
    load_corpus,
    load_knowledge_base,
    load_resolved_cases,
    load_sample_questions,
)
from orbitdesk_agent.retrieval import Retriever, excerpt_for
from orbitdesk_agent.state import Chunk


def test_every_knowledge_base_document_is_loaded():
    chunks = load_knowledge_base()
    document_ids = {c.source_id for c in chunks}
    assert document_ids == {f"KB-{i:03d}" for i in range(1, 11)}


def test_passage_ids_are_stable_and_unique():
    """Citations reference these, so a counter-based ID would be fragile."""
    chunks = load_knowledge_base()
    passage_ids = [c.passage_id for c in chunks]
    assert len(passage_ids) == len(set(passage_ids))
    assert all("#" in pid for pid in passage_ids)
    # Reloading must produce identical IDs.
    assert passage_ids == [c.passage_id for c in load_knowledge_base()]


def test_resolved_cases_carry_their_status():
    cases = load_resolved_cases()
    by_id = {c.source_id: c for c in cases}
    assert by_id["CASE-0914"].is_superseded is True
    assert by_id["CASE-0914"].superseded_reason
    assert by_id["CASE-1103"].status == "escalated"
    assert by_id["CASE-1041"].is_superseded is False


def test_case_text_includes_the_important_limit():
    """CASE-1041's limit is the answer to 'can the missed export be recovered'."""
    case = next(c for c in load_resolved_cases() if c.source_id == "CASE-1041")
    assert "did not automatically recreate" in case.text


def test_sample_questions_load():
    questions = load_sample_questions()
    assert len(questions) == 5
    assert {q["question_id"] for q in questions} == {f"Q-00{i}" for i in range(1, 6)}


def test_superseded_case_is_demoted_out_of_the_evidence_set():
    """The corpus trap: CASE-0914 retrieves well but must never be a source."""
    corpus = [
        Chunk(
            source_id="CASE-0914",
            passage_id="CASE-0914#case",
            title="Analyst created a legacy personal API token",
            section="Resolved case",
            text=(
                "Analyst needed API access for a personal script. Analyst opened "
                "Profile > Personal token and created a token linked to their "
                "user account."
            ),
            origin="resolved_case",
            status="superseded",
            superseded_reason="Legacy personal tokens were removed in OrbitDesk 4.0.",
        ),
        Chunk(
            source_id="KB-005",
            passage_id="KB-005#legacy-personal-tokens",
            title="API Credentials",
            section="Legacy Personal Tokens",
            text=(
                "Legacy personal API tokens were removed in OrbitDesk version 4.0. "
                "Guidance that tells an Analyst to create a token from Profile > "
                "Personal token is obsolete and must not be followed."
            ),
            origin="knowledge_base",
            status="current",
        ),
    ]
    retriever = Retriever(StubRegistry(), corpus)
    kept, demoted, stats = retriever.search(
        "How does an Analyst create a personal API token from their profile?"
    )

    assert all(e.source_id != "CASE-0914" for e in kept)
    assert [e.source_id for e in demoted] == ["CASE-0914"]
    assert demoted[0].demotion_reason
    assert stats["demoted"] == 1


def test_demotion_penalty_is_applied_to_the_relevance_score():
    corpus = [
        Chunk(
            source_id="CASE-0914",
            passage_id="CASE-0914#case",
            title="t",
            section="s",
            text="Analyst created a personal API token from the profile page.",
            origin="resolved_case",
            status="superseded",
        )
    ]
    retriever = Retriever(StubRegistry(), corpus)
    _, demoted, _ = retriever.search("Analyst created a personal API token")
    assert demoted[0].demoted is True
    # Penalised relative to the raw sigmoid of its own rerank logit.
    assert demoted[0].relevance < 0.5


def test_weak_evidence_is_reported_when_nothing_matches():
    corpus = [
        Chunk(
            source_id="KB-001",
            passage_id="KB-001#overview",
            title="Overview",
            section="Overview",
            text="OrbitDesk builds dashboards and sends exports.",
            origin="knowledge_base",
            status="current",
        )
    ]
    retriever = Retriever(StubRegistry(rerank_floor=-9.0), corpus)
    kept, _, stats = retriever.search("What is the airspeed velocity of a swallow?")
    assert stats["weak_evidence"] is True
    assert kept == []


def test_results_are_capped_and_ordered_by_relevance():
    retriever = Retriever(StubRegistry())
    kept, _, stats = retriever.search("Who can create an API credential?")
    assert len(kept) <= config.RERANK_TOP_K
    assert kept == sorted(kept, key=lambda e: e.relevance, reverse=True)
    assert stats["chunks_indexed"] == len(load_corpus())


def test_index_is_built_once():
    registry = StubRegistry()
    retriever = Retriever(registry)
    retriever.build_index()
    matrix = retriever._matrix
    retriever.build_index()
    assert retriever._matrix is matrix


def test_lookup_by_source_id_is_deterministic():
    """The out-of-scope route cites policy documents without searching."""
    retriever = Retriever(StubRegistry())
    found = retriever.by_source_ids(["KB-010", "KB-001"])
    assert {e.source_id for e in found} == {"KB-010", "KB-001"}
    assert all(e.relevance == 1.0 for e in found)


def test_excerpt_contains_the_passage_id_and_readable_text():
    retriever = Retriever(StubRegistry())
    evidence = retriever.by_source_ids(["KB-002"])[0]
    excerpt = excerpt_for(evidence)
    assert excerpt.startswith(evidence.passage_id)
    assert "::" in excerpt
