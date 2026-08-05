"""The graph's nodes and the predicates that route between them.

Nodes are built by ``build_nodes(registry, retriever)`` rather than defined at
module level, so the models they use are injected. The graph therefore has no
idea whether it is driving Qwen2.5 on a GPU or a dictionary of canned strings,
which is what makes the routing tests possible.

Routing predicates are pure functions of the state. They read fields, they do
not call models, and they never mutate -- so a routing decision can be
reproduced from a saved state object without any model present.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from . import attribution, config, generation, schema, triage as triage_mod, verification
from .logging_utils import traced
from .retrieval import Retriever
from .state import SupportState

log = logging.getLogger("orbitdesk.nodes")

#: Documents the deterministic routes cite. KB-010 carries the safe-response
#: rules, KB-001 the support boundaries, KB-008 the escalation policy.
POLICY_SOURCES = ["KB-010", "KB-001", "KB-008"]


def _merge_warnings(state: SupportState, new: list[str]) -> list[str]:
    existing = list(state.get("warnings", []))
    for item in new:
        if item not in existing:
            existing.append(item)
    return existing


def _last_question(text: str) -> str | None:
    """Pull the trailing question out of a clarification answer."""
    candidates = [s.strip() for s in verification.split_sentences(text) if s.strip().endswith("?")]
    return candidates[-1] if candidates else None


def build_nodes(registry, retriever: Retriever) -> dict[str, Callable]:
    """Create every node bound to a specific model registry and retriever."""

    # ---------------------------------------------------------------- ingest
    @traced("ingest")
    def ingest(state: SupportState) -> dict[str, Any]:
        question = (state.get("question") or "").strip()
        return {
            "question": question,
            "_note": f"{len(question.split())} words",
        }

    # ---------------------------------------------------------------- triage
    @traced("triage")
    def triage_node(state: SupportState) -> dict[str, Any]:
        result = triage_mod.triage(state["question"], registry)
        return {
            "classification": result.label,
            "triage_classification": result.label,
            "triage_source": result.source,
            "triage_rule_label": result.rule_label,
            "triage_model_label": result.model_label,
            "triage_signals": result.signals.to_dict(),
            "warnings": _merge_warnings(state, result.warnings),
            "_note": f"{result.label} (decided by {result.source})",
        }

    # -------------------------------------------------------------- retrieve
    @traced("retrieve")
    def retrieve(state: SupportState) -> dict[str, Any]:
        evidence, demoted, stats = retriever.search(state["question"])

        warnings: list[str] = []
        for item in demoted:
            warnings.append(
                f"{item.source_id} matched this question but is marked "
                f"'{item.status}' and was excluded from the answer. "
                f"{item.demotion_reason}"
            )

        note = (
            f"{stats['kept']} passages from {stats['distinct_documents']} "
            f"document(s), best relevance {stats['best_relevance']:.2f}"
        )
        if demoted:
            note += f", {len(demoted)} demoted"

        return {
            "evidence": evidence,
            "demoted_evidence": demoted,
            "retrieval_stats": stats,
            "warnings": _merge_warnings(state, warnings),
            "_note": note,
        }

    # -------------------------------------------------------------- generate
    @traced("generate")
    def generate(state: SupportState) -> dict[str, Any]:
        evidence = state.get("evidence", [])
        draft = generation.generate_answer(
            registry,
            state["question"],
            evidence,
            state.get("classification", "answerable"),
            force_bad_draft=bool(state.get("force_bad_draft")),
        )
        draft, attached = attribution.attach_citations(registry, draft, evidence)

        note = f"{len(draft.split())} words"
        if attached:
            note += f", {len(attached)} citation(s) attributed"
        if state.get("force_bad_draft"):
            note += " (forced unverifiable draft)"

        return {"draft_answer": draft, "critique": [], "_note": note}

    # ---------------------------------------------------------------- verify
    @traced("verify")
    def verify(state: SupportState) -> dict[str, Any]:
        draft = state.get("draft_answer", "")
        evidence = state.get("evidence", [])

        # A provisional response is assembled purely so the schema check has a
        # real object to validate. finalize() rebuilds it with the confidence
        # that this verification produces.
        provisional = schema.build_response(
            state.get("classification", "answerable"),
            draft,
            evidence,
            reason="provisional response under verification",
            confidence=0.5,
            requires_human=False,
        )

        report = verification.verify(registry, draft, evidence, provisional)

        history = list(state.get("verification_history", []))
        history.append(
            {
                "attempt": len(history) + 1,
                "passed": report.passed,
                "grounding_ratio": report.grounding_ratio,
                "cited_ids": report.cited_ids,
                "unknown_ids": report.unknown_ids,
                "violations": [v.to_dict() for v in report.violations],
            }
        )

        failed = [
            name
            for name, ok in (
                ("schema", report.schema_valid),
                ("citations", report.has_citations and report.citations_resolve),
                ("grounding", report.grounded),
                ("no_unsupported_instructions", report.no_unsupported_instructions),
            )
            if not ok
        ]
        note = (
            "PASSED"
            if report.passed
            else f"FAILED: {', '.join(failed)} (grounding {report.grounding_ratio:.0%})"
        )

        return {
            "verification": report,
            "verification_history": history,
            "_note": note,
        }

    # ---------------------------------------------------------------- revise
    @traced("revise")
    def revise(state: SupportState) -> dict[str, Any]:
        report = state.get("verification")
        critique = report.critique_lines() if report else []

        evidence = state.get("evidence", [])
        draft = generation.generate_answer(
            registry,
            state["question"],
            evidence,
            state.get("classification", "answerable"),
            critique=critique,
            previous_draft=state.get("draft_answer", ""),
            force_bad_draft=bool(state.get("force_bad_revision")),
        )
        draft, _ = attribution.attach_citations(registry, draft, evidence)
        revision_count = int(state.get("revision_count", 0)) + 1
        return {
            "draft_answer": draft,
            "critique": critique,
            "revision_count": revision_count,
            "_note": f"revision {revision_count} addressing {len(critique)} issue(s)",
        }

    # ---------------------------------------------------------------- refuse
    @traced("refuse")
    def refuse(state: SupportState) -> dict[str, Any]:
        """Deterministic out-of-scope response. No model involved."""
        signals = state.get("triage_signals", {})
        answer = generation.build_refusal(state["question"], signals)
        return {
            "draft_answer": answer,
            "evidence": retriever.by_source_ids(POLICY_SOURCES),
            "classification": "out_of_scope",
            "_note": "deterministic refusal, no model call",
        }

    # -------------------------------------------------------- weak evidence
    @traced("weak_evidence")
    def weak_evidence(state: SupportState) -> dict[str, Any]:
        """Retrieval found nothing usable, so ask rather than improvise."""
        stats = state.get("retrieval_stats", {})
        answer = generation.build_weak_evidence_clarification()
        evidence = state.get("evidence", []) or retriever.by_source_ids(["KB-008", "KB-010"])
        return {
            "draft_answer": answer,
            "evidence": evidence,
            "classification": "requires_clarification",
            "_note": f"best relevance {stats.get('best_relevance', 0):.2f} below "
            f"{config.WEAK_EVIDENCE_RELEVANCE} threshold",
        }

    # ----------------------------------------------------------- safe failure
    @traced("safe_failure")
    def safe_failure(state: SupportState) -> dict[str, Any]:
        report = state.get("verification")
        if state.get("halted_reason"):
            reason = state["halted_reason"]
        elif report and report.violations:
            reason = report.violations[0].detail
        else:
            reason = "the generated answer could not be verified against the evidence"

        return {
            "draft_answer": generation.build_safe_failure(reason),
            "classification": "safe_failure",
            "_note": f"after {state.get('revision_count', 0)} revision(s)",
        }

    # -------------------------------------------------------------- finalize
    @traced("finalize")
    def finalize(state: SupportState) -> dict[str, Any]:
        classification = state.get("classification", "answerable")
        answer = state.get("draft_answer", "")
        evidence = state.get("evidence", [])
        report = state.get("verification")
        stats = state.get("retrieval_stats", {})
        signals = state.get("triage_signals", {})

        rule_decided = state.get("triage_source") == "rule"
        confidence = schema.compute_confidence(
            classification,
            best_relevance=float(stats.get("best_relevance", 0.0)),
            grounding_ratio=report.grounding_ratio if report else 0.0,
            revision_count=int(state.get("revision_count", 0)),
            rule_decided=rule_decided,
        )

        requires_human = classification in ("requires_escalation", "safe_failure") or (
            classification == "out_of_scope"
            and bool(signals.get("unsupported_action") or signals.get("secret_solicitation"))
        )

        reason = _build_reason(state, classification, confidence)

        clarification_question = None
        if classification == "requires_clarification":
            clarification_question = _last_question(answer) or (
                "Which object and error code are you seeing?"
            )

        response = schema.build_response(
            classification,
            answer,
            evidence,
            reason=reason,
            confidence=confidence,
            requires_human=requires_human,
            clarification_question=clarification_question,
            warnings=state.get("warnings", []),
            verification=report,
        )

        # Last line of defence: the structured output is contractual, so if
        # anything upstream produced something the schema rejects, degrade to a
        # minimal valid safe failure rather than emit an invalid object.
        errors = schema.validate_response(response)
        if errors:
            log.error("final response failed schema validation: %s", errors[:2])
            response = schema.build_response(
                "safe_failure",
                generation.build_safe_failure(
                    f"the structured response did not satisfy the output schema ({errors[0]})"
                ),
                [],
                reason="Response rejected by schema validation; returned a safe failure.",
                confidence=0.15,
                requires_human=True,
                warnings=state.get("warnings", []),
            )

        return {
            "response": response,
            "_note": f"{response['classification']} @ {response['confidence']:.2f}, "
            f"{len(response['sources'])} source(s)",
        }

    return {
        "ingest": ingest,
        "triage": triage_node,
        "retrieve": retrieve,
        "generate": generate,
        "verify": verify,
        "revise": revise,
        "refuse": refuse,
        "weak_evidence": weak_evidence,
        "safe_failure": safe_failure,
        "finalize": finalize,
    }


def _build_reason(state: SupportState, classification: str, confidence: float) -> str:
    """One sentence explaining the route taken and how confident we are."""
    source = state.get("triage_source", "fallback")
    stats = state.get("retrieval_stats", {})
    report = state.get("verification")
    revisions = int(state.get("revision_count", 0))
    triaged_as = state.get("triage_classification", classification)

    parts = [f"Triage returned '{triaged_as}' via {source} logic."]
    if triaged_as != classification:
        # A later node overrode the route; say so rather than reporting the
        # final label as though triage had chosen it.
        parts.append(f"The route was later downgraded to '{classification}'.")

    if stats:
        parts.append(
            f"Retrieval kept {stats.get('kept', 0)} passage(s) from "
            f"{stats.get('distinct_documents', 0)} document(s) at best relevance "
            f"{stats.get('best_relevance', 0):.2f}."
        )
    if report is not None:
        parts.append(
            f"Verification {'passed' if report.passed else 'failed'} with "
            f"{report.grounding_ratio:.0%} of statements grounded in the evidence."
        )
    if revisions:
        parts.append(f"The answer was revised {revisions} time(s).")
    if state.get("halted_reason"):
        parts.append(f"Loop guard: {state['halted_reason']}.")

    parts.append(f"Confidence {confidence:.2f}.")
    return " ".join(parts)


# --------------------------------------------------------------------------
# Routing predicates
#
# Pure functions of the state. These are the conditional edges, and they are
# the part of the system the automated routing tests assert against.
# --------------------------------------------------------------------------


def route_after_triage(state: SupportState) -> str:
    """Out-of-scope terminates deterministically; everything else retrieves."""
    if state.get("halted_reason"):
        return "safe_failure"
    if state.get("classification") == "out_of_scope":
        return "refuse"
    return "retrieve"


def route_after_retrieve(state: SupportState) -> str:
    """No usable evidence means asking, not guessing."""
    if state.get("halted_reason"):
        return "safe_failure"

    stats = state.get("retrieval_stats", {})
    if stats.get("weak_evidence", False):
        # Escalations are exempt: KB-008 escalation guidance is generic enough
        # that a thin retrieval score should not block a legitimate handoff.
        if state.get("classification") != "requires_escalation":
            return "weak_evidence"
    return "generate"


def route_after_verify(state: SupportState) -> str:
    """Pass, revise once, or fail safely. This is the retry path."""
    if state.get("halted_reason"):
        return "safe_failure"

    report = state.get("verification")
    if report is not None and report.passed:
        return "finalize"

    # Loop guard 2 of 3: at most MAX_REVISIONS rewrites, then stop trying.
    if int(state.get("revision_count", 0)) < config.MAX_REVISIONS:
        return "revise"

    return "safe_failure"
