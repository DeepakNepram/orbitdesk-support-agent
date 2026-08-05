"""Building and validating the structured response.

The supplied ``data/output_schema.json`` is used unmodified and is the single
authority on response shape -- ``verification.check_schema`` validates against
this exact file, so the schema is enforced rather than merely documented.

Confidence is computed here by formula, never asked of the model. A number a
language model emits for its own answer is not a measurement; a number derived
from retrieval relevance, grounding ratio and revision count is at least
reproducible and can be reasoned about when it looks wrong.
"""

from __future__ import annotations

import functools
import json
from typing import Any

from . import config
from .retrieval import excerpt_for
from .state import Classification, Evidence, VerificationReport


@functools.lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    return json.loads(config.OUTPUT_SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_response(response: dict[str, Any]) -> list[str]:
    """Return a list of human-readable schema errors (empty means valid)."""
    try:
        from jsonschema import Draft202012Validator
    except ImportError:  # pragma: no cover - jsonschema is a hard dependency
        return []

    validator = Draft202012Validator(load_schema())
    errors = sorted(validator.iter_errors(response), key=lambda e: list(e.path))
    return [
        f"{'/'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
        for err in errors
    ]


def compute_confidence(
    classification: Classification,
    *,
    best_relevance: float = 0.0,
    grounding_ratio: float = 0.0,
    revision_count: int = 0,
    rule_decided: bool = False,
) -> float:
    """Derive a confidence score from measurable quantities.

    Weights: retrieval relevance says whether the corpus covers the question at
    all; grounding ratio says whether the answer actually used it. A revision
    costs 0.1 because an answer that needed rewriting has earned less trust.
    """
    if classification == "out_of_scope":
        # A rule match here is an exact pattern hit, not a judgement call.
        return 0.92 if rule_decided else 0.60
    if classification == "safe_failure":
        return 0.15
    if classification == "requires_clarification":
        return round(min(0.75, 0.35 + 0.25 * best_relevance), 2)

    score = 0.15 + 0.55 * best_relevance + 0.30 * grounding_ratio
    score -= 0.10 * revision_count
    return round(max(0.05, min(0.98, score)), 2)


def build_sources(evidence: list[Evidence], cited_ids: list[str] | None = None) -> list[dict]:
    """Emit the ``sources`` array, preferring the sources the answer cited.

    If the answer cited a subset of the evidence, only that subset is listed --
    a source array that lists everything retrieved would overstate what the
    answer actually rests on.
    """
    if cited_ids:
        wanted = {c.upper() for c in cited_ids}
        selected = [e for e in evidence if e.source_id.upper() in wanted]
        if selected:
            evidence = selected
    return [{"source_id": e.source_id, "passage": excerpt_for(e)} for e in evidence]


def build_response(
    classification: Classification,
    answer: str,
    evidence: list[Evidence],
    *,
    reason: str,
    confidence: float,
    requires_human: bool,
    clarification_question: str | None = None,
    warnings: list[str] | None = None,
    verification: VerificationReport | None = None,
) -> dict[str, Any]:
    """Assemble a response object in the supplied schema's shape."""
    cited = verification.cited_ids if verification else None
    response: dict[str, Any] = {
        "classification": classification,
        "answer": answer.strip() or "(no answer produced)",
        "sources": build_sources(evidence, cited),
        "confidence": round(float(confidence), 2),
        "requires_human": bool(requires_human),
        "reason": reason,
    }
    if clarification_question is not None:
        response["clarification_question"] = clarification_question
    if warnings:
        response["warnings"] = list(warnings)
    return response


# --------------------------------------------------------------------------
# Human-readable rendering
# --------------------------------------------------------------------------

_LABEL_TEXT = {
    "answerable": "ANSWERABLE",
    "requires_clarification": "NEEDS CLARIFICATION",
    "requires_escalation": "NEEDS ESCALATION",
    "out_of_scope": "OUT OF SCOPE",
    "safe_failure": "SAFE FAILURE",
}


def render_human(response: dict[str, Any], state: dict[str, Any] | None = None) -> str:
    """Render the readable half of the required output."""
    lines: list[str] = []
    label = _LABEL_TEXT.get(response["classification"], response["classification"])
    lines.append("=" * 72)
    lines.append(f"  {label}   (confidence {response['confidence']:.2f})")
    lines.append("=" * 72)
    lines.append("")
    lines.append(response["answer"])
    lines.append("")

    if response.get("clarification_question"):
        lines.append(f"Question back to the user: {response['clarification_question']}")
        lines.append("")

    if response["sources"]:
        lines.append("Sources")
        lines.append("-" * 72)
        for source in response["sources"]:
            passage = source["passage"]
            if len(passage) > 200:
                passage = passage[:200].rsplit(" ", 1)[0] + "..."
            lines.append(f"  [{source['source_id']}] {passage}")
        lines.append("")
    else:
        lines.append("Sources: none (no evidence was used)")
        lines.append("")

    lines.append(f"Requires human: {'yes' if response['requires_human'] else 'no'}")
    lines.append(f"Reason: {response['reason']}")

    if response.get("warnings"):
        lines.append("")
        lines.append("Warnings")
        lines.append("-" * 72)
        for warning in response["warnings"]:
            lines.append(f"  ! {warning}")

    if state:
        lines.append("")
        lines.append("Execution path")
        lines.append("-" * 72)
        lines.append("  " + " -> ".join(state.get("route_log", [])))

    return "\n".join(lines)
