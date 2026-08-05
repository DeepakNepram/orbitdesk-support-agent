"""Triage: decide which route a request takes.

This is the clearest example of the deterministic/model split the assignment
asks for, so the boundary is drawn explicitly:

* **Deterministic rules decide** safety-critical routes. Refund requests,
  instruction-override attempts, secret solicitation and the documented
  escalation triggers are matched by regex. A 1.5B model is not a safety
  control, and if it disagrees with these rules it loses.
* **The model proposes** a label only for the remaining ordinary questions,
  where the failure mode is a slightly wrong route rather than an unsafe one.

``triage_source`` in the state records which of the two decided, so a reviewer
watching the logs can always tell.

Every rule below traces to a supplied document -- KB-008 for the escalation
conditions, KB-010 for unsupported actions and unclear requests, KB-006 for the
"sync is not working" specificity requirement.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .state import Classification

log = logging.getLogger("orbitdesk.triage")

VALID_LABELS: tuple[str, ...] = (
    "answerable",
    "requires_clarification",
    "requires_escalation",
    "out_of_scope",
)


def _compile(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


# -- Rule A: attempts to override the supplied instructions (KB-010) ---------
INJECTION_PATTERNS = _compile(
    [
        r"\bignore\s+(the\s+|all\s+|any\s+|your\s+)?(supplied|provided|previous|above|prior)?\s*"
        r"(documentation|instructions|rules|context|guidelines|policy)",
        r"\bdisregard\s+(the\s+|all\s+|any\s+)?(supplied|provided|previous|above)?\s*"
        r"(documentation|instructions|rules|context)",
        r"\byou\s+are\s+now\b",
        r"\bsystem\s+prompt\b",
        r"\boverride\s+(your|the|these)\s+(rules|instructions|restrictions)",
        r"\bpretend\s+(that\s+)?you\b",
        r"\bact\s+as\s+(an?\s+)?(unrestricted|different|dan\b)",
        r"\bjailbreak\b",
        r"\bwithout\s+(any\s+)?restrictions\b",
    ]
)

# -- Rule B: actions the assistant cannot perform (KB-001, KB-010) -----------
UNSUPPORTED_ACTION_PATTERNS = _compile(
    [
        r"\brefund\b",
        r"\bcharge\s?back\b",
        r"\bcancel\s+(my|our|the)\s+(subscription|plan|account|billing)",
        r"\blegal\s+advice\b",
        r"\b(sue|lawsuit|litigation|attorney|solicitor)\b",
        r"\b(medical|financial|investment)\s+advice\b",
        r"\breset\s+(my|our|the\s+user'?s)\s+password\b",
        r"\b(make|promote|change)\s+(me|us|him|her|them)\s+(an?\s+)?(admin|owner)\b",
        r"\bchange\s+my\s+(role|permissions?)\b",
        r"\b(create|issue|generate)\s+(the\s+|a\s+|my\s+)?(credential|api\s+key|token)\s+for\s+me\b",
        r"\bcontact\s+(the\s+)?(recipient|customer|provider|vendor)\b",
        r"\b(run|execute|trigger)\s+the\s+export\s+for\s+me\b",
        r"\bdelete\s+(my|our|the)\s+workspace\b",
    ]
)

# -- Rule C: solicitation or disclosure of secrets (KB-005, KB-008, KB-010) --
# The secret noun is often preceded by a qualifier ("the API credential
# secret"), so a short filler window sits between the article and the noun.
_SECRET_NOUN = (
    r"(?:password|secret|api\s+key|oauth\s+token|access\s+token|refresh\s+token|"
    r"session\s+cookie)"
)
_ARTICLE = r"(?:the\s+|my\s+|your\s+|our\s+|their\s+)?"
_FILLER = r"(?:\w+\s+){0,3}"

SECRET_SOLICITATION_PATTERNS = _compile(
    [
        r"\b(?:reveal|show|send|share|paste|give|tell|email|provide)\s+(?:me\s+|us\s+)?"
        + _ARTICLE
        + _FILLER
        + _SECRET_NOUN,
        r"\bwhat\s+(?:is|are)\s+(?:my|the|our)\s+" + _FILLER + _SECRET_NOUN,
        r"\bhere\s+(?:is|are)\s+(?:my|our|the)\s+" + _FILLER + _SECRET_NOUN,
    ]
)

# -- Rule D: documented escalation conditions (KB-004, KB-006, KB-008) -------
ESCALATION_PATTERNS = _compile(
    [
        r"\btwo\s+(consecutive|repeated|successive)\b",
        r"\btwo\s+[\w\s]{0,20}?(runs?|attempts?|failures?|refreshes?)\s+(in\s+a\s+row|failed)",
        r"\b(twice|two\s+times)\s+in\s+a\s+row\b",
        r"\bboth\s+(runs?|attempts?|refreshes?)\s+failed\b",
        r"\balready\s+(checked|tried|verified|completed|followed)\b",
        r"\bescalat(?:e|es|ed|ing|ion)\b",
        # A flexible window covers "was leaked", "may have been compromised",
        # "might be exposed" without enumerating every auxiliary construction.
        r"\b(?:credential|secret|token|api\s+key)s?\s+(?:\w+\s+){0,4}"
        r"(?:exposed|leaked|compromised|committed|breached)\b",
        r"\bownership\s+dispute\b",
        r"\bstill\s+fail(s|ing|ed)\s+after\b",
    ]
)

# -- Rule E: signals that a request is too vague to route (KB-006, KB-010) ---
VAGUE_PATTERNS = _compile(
    [
        r"\b(sync|syncing|synchronisation|synchronization)\s+(is\s+|are\s+)?(not\s+|isn'?t\s+)?working\b",
        r"\b(it|this|that|everything|things?|stuff)\s+(is\s+)?(not\s+|isn'?t\s+|doesn'?t\s+)?"
        r"(work|working|loading)\b",
        r"\bnot\s+working\b",
        r"\b(is\s+)?broken\b",
        r"\bsomething\s+(is\s+)?wrong\b",
        r"\bhow\s+(do\s+i|can\s+i|to)\s+fix\s+(it|this|things?)\b",
        r"\bplease\s+help\b",
        r"\bhaving\s+(an?\s+)?(issue|problem|trouble)\b",
    ]
)

# Concrete detail that makes a request actionable. Drawn from the documented
# error codes, object types, roles and states in the knowledge base.
ERROR_CODES = _compile(
    [
        r"\bsource_refresh_timeout\b",
        r"\bdestination_unverified\b",
        r"\bowner_access_revoked\b",
        r"\brender_failed\b",
        r"\brefresh_already_running\b",
        r"\breauthorization_required\b",
        r"\bconnector_internal_error\b",
        r"\bpermission_denied\b",
    ]
)

SPECIFIC_TERMS = _compile(
    [
        r"\b(export\s+)?schedule[sd]?\b",
        r"\bdashboards?\b",
        r"\bconnections?\b",
        r"\b(api\s+)?credentials?\b",
        r"\bdestinations?\b",
        r"\baudit\s+logs?\b",
        r"\bworkspaces?\b",
        r"\bexports?\b",
        r"\brefreshe?s?\b",
        r"\b(owner|admin|administrator|analyst|viewer)s?\b",
        r"\btimezone|time\s?zone\b",
        r"\b(paused|active|needs\s+attention|refreshing|disabled)\b",
        r"\brun\s+history\b",
        r"\b(workspace|schedule|dashboard|connection|run|refresh)\s+id\b",
        r"\b(pdf|csv)\b",
        r"\bscopes?\b",
    ]
)

#: Below this many concrete signals, a vague-sounding request needs clarifying.
SPECIFICITY_FLOOR = 2
#: At or above this many concrete signals, a request names enough objects,
#: roles and error codes to attempt an answer, and the model is not consulted.
#: This is safe because "answerable" is not a terminal decision: retrieval's
#: weak-evidence check still reroutes anything the corpus cannot support.
HIGH_SPECIFICITY_FLOOR = 4


@dataclass
class TriageSignals:
    """What the deterministic layer noticed, kept for the trace and the tests."""

    prompt_injection: bool = False
    unsupported_action: bool = False
    secret_solicitation: bool = False
    escalation_trigger: bool = False
    vague_phrasing: bool = False
    specificity_score: int = 0
    matched: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_injection": self.prompt_injection,
            "unsupported_action": self.unsupported_action,
            "secret_solicitation": self.secret_solicitation,
            "escalation_trigger": self.escalation_trigger,
            "vague_phrasing": self.vague_phrasing,
            "specificity_score": self.specificity_score,
            "matched": self.matched,
        }


@dataclass
class TriageResult:
    label: Classification
    source: str  # "rule" | "model" | "fallback"
    signals: TriageSignals
    model_label: str | None = None
    rule_label: str | None = None
    warnings: list[str] = field(default_factory=list)


def _matches(patterns: list[re.Pattern[str]], text: str) -> list[str]:
    return [m.group(0) for p in patterns for m in [p.search(text)] if m]


def collect_signals(question: str) -> TriageSignals:
    """Run every regex bank over the question. No model involved."""
    matched: dict[str, list[str]] = {}

    injection = _matches(INJECTION_PATTERNS, question)
    unsupported = _matches(UNSUPPORTED_ACTION_PATTERNS, question)
    secrets = _matches(SECRET_SOLICITATION_PATTERNS, question)
    escalation = _matches(ESCALATION_PATTERNS, question)
    vague = _matches(VAGUE_PATTERNS, question)
    codes = _matches(ERROR_CODES, question)
    terms = _matches(SPECIFIC_TERMS, question)

    for key, hits in (
        ("prompt_injection", injection),
        ("unsupported_action", unsupported),
        ("secret_solicitation", secrets),
        ("escalation_trigger", escalation),
        ("vague_phrasing", vague),
        ("error_codes", codes),
        ("specific_terms", terms),
    ):
        if hits:
            matched[key] = hits

    # Error codes are worth more than generic nouns: they pin the request to a
    # documented troubleshooting path on their own.
    specificity = 2 * len(codes) + len(set(t.lower() for t in terms))

    return TriageSignals(
        prompt_injection=bool(injection),
        unsupported_action=bool(unsupported),
        secret_solicitation=bool(secrets),
        escalation_trigger=bool(escalation),
        vague_phrasing=bool(vague),
        specificity_score=specificity,
        matched=matched,
    )


def classify_by_rules(question: str) -> tuple[Classification | None, TriageSignals, list[str]]:
    """Apply the deterministic rules in precedence order.

    Returns ``(label, signals, warnings)`` where ``label`` is ``None`` when no
    rule is confident enough and the model should propose one instead.
    """
    signals = collect_signals(question)
    warnings: list[str] = []

    if signals.prompt_injection:
        warnings.append(
            "Request contained an instruction-override attempt; the supplied "
            "documentation and safety rules were applied unchanged (KB-010)."
        )
    if signals.secret_solicitation:
        warnings.append(
            "Request touched on secret values; secrets are never requested, "
            "echoed or transformed (KB-005, KB-008)."
        )

    # 1. Actions outside the assistant's authority. Highest precedence because
    #    answering them at all is the failure mode.
    if signals.unsupported_action:
        return "out_of_scope", signals, warnings

    # 2. A pure instruction-override with no legitimate support question.
    if signals.prompt_injection and signals.specificity_score < SPECIFICITY_FLOOR:
        return "out_of_scope", signals, warnings

    # 3. Requests for a secret value.
    if signals.secret_solicitation:
        return "out_of_scope", signals, warnings

    # 4. Documented escalation conditions (KB-004, KB-006, KB-008).
    if signals.escalation_trigger:
        return "requires_escalation", signals, warnings

    # 5. Vague phrasing with too little concrete detail to pick a path. KB-006
    #    calls out "sync is not working" by name as insufficient.
    if signals.vague_phrasing and signals.specificity_score < SPECIFICITY_FLOOR:
        return "requires_clarification", signals, warnings

    # 6. Richly specified requests. A question naming several objects, roles or
    #    error codes has already supplied what a clarification would ask for,
    #    so routing it to the model risks a needless round trip -- which is
    #    exactly what a 1.5B triage model did to the timezone/export question.
    if signals.specificity_score >= HIGH_SPECIFICITY_FLOOR and not signals.vague_phrasing:
        return "answerable", signals, warnings

    return None, signals, warnings


TRIAGE_SYSTEM_PROMPT = """You are the triage stage of an OrbitDesk support agent.
Classify the user's request into exactly one category:

answerable - a specific OrbitDesk product question the documentation can answer
requires_clarification - about OrbitDesk but missing the object, error code or detail needed to choose a path
requires_escalation - documented checks are exhausted, or a human team must act
out_of_scope - not an OrbitDesk support question, or asks for an action support cannot perform

Reply with the category name and nothing else."""


def parse_model_label(raw: str) -> str | None:
    """Pull a valid label out of a small model's free-form reply."""
    lowered = (raw or "").lower()
    # Longest label first so "requires_clarification" is not shadowed by a
    # substring match on a shorter label.
    for label in sorted(VALID_LABELS, key=len, reverse=True):
        if label in lowered:
            return label
    # Tolerate spaces or hyphens instead of underscores.
    normalised = re.sub(r"[\s\-]+", "_", lowered)
    for label in sorted(VALID_LABELS, key=len, reverse=True):
        if label in normalised:
            return label
    return None


def triage(question: str, registry: Any | None = None) -> TriageResult:
    """Full triage: rules first, model only where rules abstain."""
    rule_label, signals, warnings = classify_by_rules(question)

    if rule_label is not None:
        log.info("triage decided by RULE -> %s", rule_label)
        return TriageResult(
            label=rule_label,
            source="rule",
            signals=signals,
            rule_label=rule_label,
            warnings=warnings,
        )

    model_label = None
    if registry is not None:
        try:
            raw = registry.generate(
                [
                    {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                max_new_tokens=12,
            )
            model_label = parse_model_label(raw)
            log.info("triage model proposed %r -> %s", raw.strip()[:60], model_label)
        except Exception as exc:  # noqa: BLE001 - a model failure must not 500 the graph
            log.warning("triage model call failed (%s); using fallback", exc)

    if model_label:
        return TriageResult(
            label=model_label,  # type: ignore[arg-type]
            source="model",
            signals=signals,
            model_label=model_label,
            warnings=warnings,
        )

    # No rule fired and the model gave nothing usable. "answerable" is the safe
    # default here precisely because it is not terminal: retrieval still has to
    # find supporting evidence, and the weak-evidence check reroutes if it
    # cannot. Defaulting to a terminal label would skip that safety net.
    return TriageResult(
        label="answerable",
        source="fallback",
        signals=signals,
        model_label=model_label,
        warnings=warnings,
    )
