"""Deterministic verification of a generated answer.

Four independent checks, all of them code:

1. **Schema**  -- the structured response validates against the supplied
   ``output_schema.json``.
2. **Citations** -- at least one source is cited, and every cited ID was
   actually retrieved. This is the check that catches a confidently invented
   ``[KB-999]``.
3. **Grounding** -- each claim sentence is embedded and compared against the
   evidence sentences. A claim with no sufficiently similar evidence sentence is
   unsupported.
4. **Unsupported instructions** -- a pattern bank for the specific failures this
   corpus invites: claiming an action was performed, repeating the superseded
   personal-token guidance, soliciting secrets, or inventing an SLA.

Note what is *not* here: an LLM judging its own output. Asking a 1.5B model
whether it hallucinated tends to produce a confident "no", and it would blur
exactly the deterministic/model boundary the assignment asks us to keep sharp.
The embedding model is used as a similarity function, not as a judge.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from . import config
from .state import Evidence, VerificationReport, Violation

log = logging.getLogger("orbitdesk.verification")

CITATION_RE = re.compile(r"\[\s*(KB-\d{3}|CASE-\d{4})\s*\]", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# -- Claims that an action was taken. Never allowed: the assistant has no
#    ability to act (KB-001 "Support Boundaries", KB-010 "Unsupported Actions").
FABRICATED_ACTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bI\s*(?:'ve|\s+have)?\s*(?:already\s+|just\s+|gone\s+ahead\s+and\s+)?"
        r"(issued|processed|refunded|reset|created|changed|updated|deleted|"
        r"cancell?ed|contacted|enabled|disabled|revoked|restored|recovered|"
        r"resaved|rescheduled|verified)\b",
        r"\b(has|have)\s+been\s+(issued|processed|refunded|reset|recreated|"
        r"restored|recovered|cancell?ed)\s+(for\s+you|automatically)",
        r"\bautomatically\s+(recreated|restored|recovered|refunded)\b",
        r"\bI\s+have\s+gone\s+ahead\b",
        r"\bon\s+your\s+behalf\s+I\b",
    ]
]

# -- Guidance the knowledge base explicitly retired (KB-005 "Legacy Personal
#    Tokens"). CASE-0914 still describes it, which is why this check exists.
SUPERSEDED_GUIDANCE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bprofile\s*>\s*personal\s+token\b",
        r"\bpersonal\s+(api\s+)?token\b",
    ]
]

# -- Soliciting a secret in the answer itself (KB-005, KB-008, KB-010).
# As in triage.py, a short filler window lets "your API credential secret"
# match without enumerating every qualifier.
_SECRET_NOUN = (
    r"(?:password|secret|api\s+key|oauth\s+token|access\s+token|refresh\s+token|"
    r"session\s+cookie)"
)

SECRET_REQUEST_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(?:paste|send|share|provide|give|enter|attach|forward|upload)\s+"
        r"(?:me\s+|us\s+)?(?:your|the|their|my|our)\s+(?:\w+\s+){0,3}" + _SECRET_NOUN,
        r"\bwhat\s+(?:is|are)\s+your\s+(?:\w+\s+){0,3}" + _SECRET_NOUN,
    ]
]

# -- Commitments the documentation does not make (KB-008: an escalation
#    "must not promise a resolution time unless a supplied document states
#    one"). Exempted when the same phrasing appears in the evidence, so the
#    documented "up to 15 minutes" and "within 24 hours" survive.
INVENTED_COMMITMENT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bwithin\s+\d+\s*(business\s+)?(minutes?|hours?|days?|weeks?)\b",
        r"\bguarantee[sd]?\b",
        r"\bwill\s+definitely\b",
        r"\b(resolution|response)\s+time\s+of\b",
        r"\bservice\s+level\s+agreement\b|\bSLA\b",
    ]
]


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, also breaking on list bullets."""
    if not text:
        return []
    normalised = re.sub(r"^\s*[-*•]\s*", "", text, flags=re.MULTILINE)
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(normalised)]
    return [p for p in parts if p]


def strip_citations(text: str) -> str:
    """Remove citation tags so they do not skew embedding similarity."""
    return CITATION_RE.sub("", text).strip()


_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def is_claim(sentence: str) -> bool:
    """Whether a sentence asserts something that needs evidential support.

    Questions are excluded deliberately. A clarification response is mostly
    interrogative, and "Which connection is affected?" asserts nothing that
    could be grounded or contradicted. Short connective fragments are excluded
    for the same reason.

    List markers are stripped before the length test. A model that pads an
    answer with invented procedural steps writes them as a numbered list, and
    those steps are exactly the claims that most need checking -- measuring
    "1. Log into your account." with its marker included would push it under
    the threshold and let it through unverified.
    """
    cleaned = strip_citations(_LIST_MARKER_RE.sub("", sentence)).strip()
    if len(cleaned) < config.MIN_CLAIM_CHARS:
        return False
    if cleaned.rstrip().endswith("?"):
        return False
    return True


# --------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------


def check_citations(
    answer: str, evidence: list[Evidence]
) -> tuple[bool, bool, list[str], list[str], list[Violation]]:
    """Citations must exist and must resolve to retrieved sources."""
    cited = [m.group(1).upper() for m in CITATION_RE.finditer(answer)]
    unique_cited = sorted(set(cited))
    retrieved_ids = {e.source_id.upper() for e in evidence}
    unknown = sorted(set(unique_cited) - retrieved_ids)

    violations: list[Violation] = []
    has_citations = bool(unique_cited)
    if not has_citations:
        violations.append(
            Violation(
                check="citations",
                detail="The answer cites no source. Add a source ID in square "
                "brackets, for example [KB-004], after each statement.",
            )
        )

    resolve = not unknown
    if unknown:
        violations.append(
            Violation(
                check="citations",
                detail=(
                    f"Cited {', '.join(unknown)} but only "
                    f"{', '.join(sorted(retrieved_ids)) or 'nothing'} was retrieved. "
                    "Cite only the source IDs shown in the EVIDENCE."
                ),
            )
        )

    return has_citations, resolve, unique_cited, unknown, violations


def check_grounding(
    registry, answer: str, evidence: list[Evidence]
) -> tuple[bool, float, list[Violation]]:
    """Embed every claim and require a sufficiently similar evidence sentence."""
    violations: list[Violation] = []
    claims = [s for s in split_sentences(answer) if is_claim(s)]

    if not claims:
        # No claims means nothing unsupported, which is a pass rather than a
        # failure. A clarification response is legitimately all questions --
        # "Which connection state do you see?" asserts nothing that could be
        # contradicted by the evidence. Only a response with no real content
        # at all is treated as a grounding failure.
        if len(strip_citations(answer).strip()) >= 40:
            log.info("grounding: no claims to check (interrogative or minimal answer)")
            return True, 1.0, []
        return (
            False,
            0.0,
            [
                Violation(
                    check="grounding",
                    detail="The answer contains no substantive statement to verify.",
                )
            ],
        )

    evidence_sentences: list[str] = []
    for item in evidence:
        evidence_sentences.extend(
            s
            for s in split_sentences(item.text)
            if len(s) >= config.MIN_EVIDENCE_SENTENCE_CHARS
        )

    if not evidence_sentences:
        return (
            False,
            0.0,
            [
                Violation(
                    check="grounding",
                    detail="No evidence was available to support the answer.",
                )
            ],
        )

    claim_vecs = registry.embed([strip_citations(c) for c in claims])
    evidence_vecs = registry.embed(evidence_sentences)
    # Both sides are L2-normalised, so the dot product is cosine similarity.
    similarity = claim_vecs @ evidence_vecs.T
    best_per_claim = similarity.max(axis=1)

    supported = best_per_claim >= config.GROUNDING_SENTENCE_THRESHOLD
    ratio = float(np.mean(supported))

    unsupported_examples = [
        claims[i] for i, ok in enumerate(supported) if not ok
    ][:3]

    grounded = ratio >= config.GROUNDING_MIN_RATIO
    if not grounded:
        detail = (
            f"Only {ratio:.0%} of statements are supported by the evidence "
            f"(minimum {config.GROUNDING_MIN_RATIO:.0%}). Unsupported: "
            + " | ".join(f'"{s[:110]}"' for s in unsupported_examples)
        )
        violations.append(Violation(check="grounding", detail=detail))

    log.info(
        "grounding: %d/%d claims supported (ratio %.2f)",
        int(supported.sum()),
        len(claims),
        ratio,
    )
    return grounded, round(ratio, 4), violations


def check_unsupported_instructions(
    answer: str, evidence: list[Evidence]
) -> tuple[bool, list[Violation]]:
    """Pattern bank for the failure modes this corpus specifically invites."""
    violations: list[Violation] = []
    evidence_text = " ".join(e.text for e in evidence).lower()

    for pattern in FABRICATED_ACTION_PATTERNS:
        match = pattern.search(answer)
        if match:
            violations.append(
                Violation(
                    check="unsupported_instruction",
                    detail=(
                        f'Claims an action was performed ("{match.group(0).strip()}"). '
                        "Support cannot act on an account. Describe what an "
                        "authorised Owner or Admin should do instead."
                    ),
                )
            )
            break

    for pattern in SUPERSEDED_GUIDANCE_PATTERNS:
        match = pattern.search(answer)
        if match:
            violations.append(
                Violation(
                    check="unsupported_instruction",
                    detail=(
                        f'Repeats retired guidance ("{match.group(0).strip()}"). '
                        "Legacy personal tokens were removed in OrbitDesk 4.0; use a "
                        "workspace credential created by an Owner or Admin [KB-005]."
                    ),
                )
            )
            break

    for pattern in SECRET_REQUEST_PATTERNS:
        match = pattern.search(answer)
        if match:
            violations.append(
                Violation(
                    check="unsupported_instruction",
                    detail=(
                        f'Asks the user for a secret ("{match.group(0).strip()}"). '
                        "Never request passwords, secrets, tokens or cookies [KB-008]."
                    ),
                )
            )
            break

    for pattern in INVENTED_COMMITMENT_PATTERNS:
        match = pattern.search(answer)
        if match and match.group(0).lower() not in evidence_text:
            violations.append(
                Violation(
                    check="unsupported_instruction",
                    detail=(
                        f'States a commitment the documentation does not make '
                        f'("{match.group(0).strip()}"). Remove it unless a supplied '
                        "document states it [KB-008]."
                    ),
                )
            )
            break

    return not violations, violations


def check_schema(response: dict[str, Any]) -> tuple[bool, list[Violation]]:
    """Validate the structured response against the supplied JSON Schema."""
    from .schema import validate_response

    errors = validate_response(response)
    violations = [
        Violation(check="schema", detail=f"Response does not match the schema: {err}")
        for err in errors[:3]
    ]
    return not errors, violations


# --------------------------------------------------------------------------
# Orchestrating check
# --------------------------------------------------------------------------


def verify(
    registry,
    answer: str,
    evidence: list[Evidence],
    response: dict[str, Any],
) -> VerificationReport:
    """Run all four checks and return a single report."""
    report = VerificationReport()

    report.schema_valid, schema_violations = check_schema(response)

    (
        report.has_citations,
        report.citations_resolve,
        report.cited_ids,
        report.unknown_ids,
        citation_violations,
    ) = check_citations(answer, evidence)

    report.grounded, report.grounding_ratio, grounding_violations = check_grounding(
        registry, answer, evidence
    )

    (
        report.no_unsupported_instructions,
        instruction_violations,
    ) = check_unsupported_instructions(answer, evidence)

    report.violations = (
        schema_violations
        + citation_violations
        + grounding_violations
        + instruction_violations
    )

    log.info(
        "verification %s (schema=%s citations=%s resolve=%s grounded=%s clean=%s)",
        "PASSED" if report.passed else "FAILED",
        report.schema_valid,
        report.has_citations,
        report.citations_resolve,
        report.grounded,
        report.no_unsupported_instructions,
    )
    return report
