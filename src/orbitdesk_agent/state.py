"""The shared typed state that flows through the graph.

``SupportState`` is the single object every node reads from and writes to. It is
deliberately flat and JSON-serialisable so that a complete run can be dumped to
disk and inspected afterwards -- the trace *is* the audit log.

Nothing in here imports torch or transformers, which is what lets the routing
tests exercise the whole graph with stubbed models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypedDict

#: The five terminal classifications, matching ``data/output_schema.json``.
Classification = Literal[
    "answerable",
    "requires_clarification",
    "requires_escalation",
    "out_of_scope",
    "safe_failure",
]

#: Where a triage decision came from. Recorded so that a reviewer can see at a
#: glance whether deterministic code or the language model made the call.
DecisionSource = Literal["rule", "model", "fallback", "retrieval"]


@dataclass
class Chunk:
    """One retrievable passage from the knowledge base or a resolved case."""

    source_id: str  # e.g. "KB-004" or "CASE-1041"
    passage_id: str  # e.g. "KB-004#run-sequence" -- stable across runs
    title: str
    section: str
    text: str
    origin: Literal["knowledge_base", "resolved_case"]
    status: str  # "current" | "resolved" | "escalated" | "superseded"
    superseded_reason: str | None = None

    @property
    def is_superseded(self) -> bool:
        return self.status == "superseded"


@dataclass
class Evidence:
    """A chunk that survived retrieval, with the scores that got it there."""

    source_id: str
    passage_id: str
    title: str
    section: str
    text: str
    origin: str
    status: str
    dense_score: float
    rerank_score: float
    relevance: float  # sigmoid(rerank_score), penalised if superseded
    demoted: bool = False
    demotion_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Violation:
    """A single verification failure, phrased so it can be fed back as critique."""

    check: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    """Outcome of the four deterministic verification checks."""

    schema_valid: bool = False
    has_citations: bool = False
    citations_resolve: bool = False
    grounded: bool = False
    no_unsupported_instructions: bool = False
    grounding_ratio: float = 0.0
    cited_ids: list[str] = field(default_factory=list)
    unknown_ids: list[str] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.schema_valid
            and self.has_citations
            and self.citations_resolve
            and self.grounded
            and self.no_unsupported_instructions
        )

    def critique_lines(self) -> list[str]:
        """Turn failures into instructions the generator can actually act on."""
        return [f"{v.check}: {v.detail}" for v in self.violations]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["passed"] = self.passed
        return payload


@dataclass
class NodeVisit:
    """One entry in the execution trace."""

    order: int
    node: str
    duration_ms: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SupportState(TypedDict, total=False):
    """Shared graph state.

    Grouped by the node that owns each field. A node may read anything but
    should only write the fields listed under its own heading.
    """

    # -- input -------------------------------------------------------------
    question_id: str
    question: str
    trace_id: str

    # -- triage ------------------------------------------------------------
    classification: Classification
    #: What triage decided, preserved separately because later nodes may
    #: override ``classification`` (weak evidence downgrades to clarification,
    #: a failed verification downgrades to safe failure). Keeping both means
    #: the reason string can describe the route honestly.
    triage_classification: Classification
    triage_rule_label: str | None
    triage_model_label: str | None
    triage_source: DecisionSource
    triage_signals: dict[str, Any]

    # -- retrieval ---------------------------------------------------------
    evidence: list[Evidence]
    demoted_evidence: list[Evidence]
    retrieval_stats: dict[str, Any]

    # -- generation --------------------------------------------------------
    draft_answer: str
    revision_count: int
    critique: list[str]

    # -- verification ------------------------------------------------------
    verification: VerificationReport | None
    verification_history: list[dict[str, Any]]

    # -- control / observability -------------------------------------------
    node_log: list[NodeVisit]
    visit_counts: dict[str, int]
    route_log: list[str]
    timings: dict[str, float]
    warnings: list[str]
    halted_reason: str | None

    # -- output ------------------------------------------------------------
    response: dict[str, Any]

    # -- debug hooks -------------------------------------------------------
    #: Corrupt the first draft only, so a demo shows the full recovery loop
    #: generate -> verify(fail) -> revise -> verify(pass) -> finalize.
    force_bad_draft: bool
    #: Corrupt the revision too, so a demo shows the terminal safe-failure path.
    force_bad_revision: bool


def new_state(
    question: str,
    question_id: str = "AD-HOC",
    *,
    force_bad_draft: bool = False,
    force_bad_revision: bool = False,
) -> SupportState:
    """Build a fully-initialised state so no node has to guess at defaults."""
    import uuid

    return SupportState(
        question_id=question_id,
        question=question.strip(),
        trace_id=uuid.uuid4().hex[:12],
        classification="answerable",
        triage_classification="answerable",
        triage_rule_label=None,
        triage_model_label=None,
        triage_source="fallback",
        triage_signals={},
        evidence=[],
        demoted_evidence=[],
        retrieval_stats={},
        draft_answer="",
        revision_count=0,
        critique=[],
        verification=None,
        verification_history=[],
        node_log=[],
        visit_counts={},
        route_log=[],
        timings={},
        warnings=[],
        halted_reason=None,
        response={},
        force_bad_draft=force_bad_draft,
        force_bad_revision=force_bad_revision,
    )
