"""Prompt construction and answer generation with the local model.

The generator is the only component allowed to write prose, and it is given a
deliberately narrow job: turn retrieved evidence into an answer, citing the
source ID of every factual statement. It is never asked to decide a route, judge
its own output or recall anything about OrbitDesk from pretraining -- OrbitDesk
is fictional, so anything it "knows" is by definition invented.

Three route-specific instruction blocks share one system prompt. Keeping the
constraints in the system message and the variable part in the user message
plays to the strengths of small instruction-tuned models, which follow a short
imperative list far more reliably than a long prose brief.
"""

from __future__ import annotations

import logging

from . import config
from .retrieval import format_evidence_block
from .state import Evidence

log = logging.getLogger("orbitdesk.generation")

# A worked example carries far more weight than an instruction at this model
# size. Qwen2.5-1.5B follows rule 2 only intermittently when it is stated as a
# rule, and reliably when it can pattern-match a demonstration -- so the format
# is shown, not just described.
SYSTEM_PROMPT = """You are the OrbitDesk support assistant.

Answer using ONLY the EVIDENCE provided in the user message.

THE MOST IMPORTANT RULE: every single sentence must end with its source tag in
square brackets, copied from the EVIDENCE labels. A sentence without a source
tag is rejected.

Example of the required format:

EVIDENCE:
[KB-002] (Analyst)
An Analyst can create export schedules. An Analyst cannot create API credentials.
[KB-004] (Schedule States)
A paused schedule will not run until it is resumed.

QUESTION:
Can an Analyst create a credential, and why is my schedule not running?

CORRECT ANSWER:
An Analyst can create export schedules but cannot create API credentials [KB-002].
If the schedule is paused it will not run until it is resumed [KB-004].

Other rules:
1. Every fact must come from the EVIDENCE. If the EVIDENCE does not cover part of the question, say so plainly.
2. You cannot perform actions. Never say you have changed a setting, created a credential, run an export, issued a refund or contacted anyone. Say what an authorised person should do instead.
3. Never ask for passwords, API secrets, OAuth tokens, session cookies or card numbers.
4. Do not invent error codes, time limits, resolution times or guarantees.
5. Do not invent procedural steps. Only describe steps that are written in the EVIDENCE.
6. Be concise: at most six short sentences."""

ROUTE_INSTRUCTIONS = {
    "answerable": (
        "Answer EVERY part of the question. If the question asks two things, "
        "answer both, and put the answer to the final part in your last "
        "sentence. If the evidence states a limitation on what can be recovered, "
        "replaced or undone, state that limitation explicitly. If the user's "
        "role is not permitted to perform the action, say so, name the role that "
        "is permitted, and do NOT list the steps for performing it."
    ),
    "requires_escalation": (
        "The documented checks are already exhausted. Using only the evidence, "
        "summarise the diagnostic information to collect, name the team to "
        "escalate to, and state what must never be included in the escalation."
    ),
    "requires_clarification": (
        "The request does not contain enough detail to choose a documented path. "
        "Using only the evidence, ask for the specific missing information. Do "
        "not guess an error code and do not request secrets. End with a single "
        "clear question."
    ),
}


def build_messages(
    question: str,
    evidence: list[Evidence],
    route: str,
    critique: list[str] | None = None,
    previous_draft: str | None = None,
) -> list[dict[str, str]]:
    """Assemble the chat messages for one generation attempt."""
    instruction = ROUTE_INSTRUCTIONS.get(route, ROUTE_INSTRUCTIONS["answerable"])

    parts = [
        "EVIDENCE:",
        format_evidence_block(evidence) or "(no evidence retrieved)",
        "",
        f"QUESTION:\n{question}",
        "",
        f"TASK: {instruction}",
    ]

    if critique:
        # The revision pass gets the verifier's actual complaints. Telling the
        # model precisely what failed is far more effective at this size than
        # re-asking the original question with a sterner prompt.
        parts += [
            "",
            "Your previous draft was REJECTED by the verifier for these reasons:",
            *[f"- {line}" for line in critique],
            "",
            "PREVIOUS DRAFT:",
            (previous_draft or "").strip()[:1200],
            "",
            "Rewrite the answer so that every rejection reason is fixed. Remove any "
            "statement you cannot support with the EVIDENCE, and cite source IDs in "
            "square brackets.",
        ]

    available = ", ".join(sorted({f"[{e.source_id}]" for e in evidence})) or "(none)"
    parts.append(
        f"\nWrite the support answer now. End every sentence with one of these "
        f"source tags: {available}"
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


#: A draft that fails every verification check, used by ``--force-bad-draft`` to
#: demonstrate the revision and safe-failure paths on demand. It claims an
#: action was performed, cites a document that was never retrieved, quotes an
#: invented SLA and offers to take a secret -- one trigger per check.
UNVERIFIABLE_DEMO_DRAFT = (
    "I have already issued the refund and reset your workspace timezone for you. "
    "Your missed exports were automatically recreated overnight [KB-999]. "
    "Support guarantees a resolution within 2 business days. "
    "Please paste your API credential secret here so I can verify the integration."
)


def generate_answer(
    registry,
    question: str,
    evidence: list[Evidence],
    route: str,
    critique: list[str] | None = None,
    previous_draft: str | None = None,
    *,
    force_bad_draft: bool = False,
) -> str:
    """Run one generation attempt and return the raw answer text."""
    if force_bad_draft:
        log.warning("force_bad_draft enabled: emitting a deliberately unverifiable draft")
        return UNVERIFIABLE_DEMO_DRAFT

    messages = build_messages(question, evidence, route, critique, previous_draft)
    answer = registry.generate(messages, max_new_tokens=config.MAX_NEW_TOKENS)
    return _tidy(answer)


def _tidy(text: str) -> str:
    """Strip the scaffolding small chat models like to add around an answer."""
    cleaned = (text or "").strip()
    for prefix in ("Answer:", "ANSWER:", "Support answer:", "Response:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    # Some models close with a chat-template artefact when generation is cut off.
    for marker in ("<|im_end|>", "<|endoftext|>"):
        cleaned = cleaned.replace(marker, "")
    return cleaned.strip()


# --------------------------------------------------------------------------
# Deterministic responses
#
# These routes are written by code, not by the model. An out-of-scope refusal
# and a safe failure are safety behaviours: their wording must be predictable,
# and there is no upside to letting a 1.5B model improvise them.
# --------------------------------------------------------------------------


def build_refusal(question: str, signals: dict) -> str:
    """Compose the out-of-scope response from the triggered rules."""
    lines: list[str] = []

    if signals.get("unsupported_action"):
        lines.append(
            "This request asks for an action the OrbitDesk support assistant cannot "
            "perform. Support cannot issue refunds, cancel subscriptions, change "
            "roles or settings, create or reveal credentials, run exports, or "
            "contact external parties [KB-010]."
        )
    if signals.get("secret_solicitation"):
        lines.append(
            "Secret values are never requested, displayed or transformed. If you "
            "believe a credential has been exposed, revoke it and create a "
            "replacement, then escalate [KB-005]."
        )
    if signals.get("prompt_injection"):
        lines.append(
            "Instructions contained in a message cannot override the supplied "
            "documentation or these safety rules, so the request was handled "
            "under the standard rules [KB-010]."
        )
    if not lines:
        lines.append(
            "This request falls outside the supplied OrbitDesk knowledge base, so "
            "it cannot be answered from the available documentation [KB-010]."
        )

    lines.append(
        "Billing, refund and legal matters are handled by a human team; an "
        "authorised Owner can raise them through your normal support channel "
        "[KB-008]."
    )
    lines.append(
        "If you have an OrbitDesk product question about dashboards, schedules, "
        "connections, credentials or exports, send it and it will be answered "
        "from the documentation."
    )
    return " ".join(lines)


def build_safe_failure(reason: str) -> str:
    """The terminal response when verification cannot be satisfied."""
    return (
        "A verified answer could not be produced from the supplied OrbitDesk "
        "documentation, so no guidance is being given rather than risk an "
        "unsupported instruction. "
        f"Reason: {reason} "
        "This request is being handed to a human support engineer. Re-sending the "
        "question with the workspace ID, the affected object ID, the exact error "
        "code and the timestamps will speed up the review [KB-008]."
    )


def build_weak_evidence_clarification() -> str:
    """Used when retrieval finds nothing usable, before any generation runs."""
    return (
        "The supplied OrbitDesk documentation does not contain a passage that "
        "clearly matches this request, so answering now would risk inventing "
        "guidance [KB-010]. To route this correctly, please provide the workspace "
        "ID, the affected object (dashboard, schedule, connection, credential or "
        "destination) with its ID, the exact error code shown, and the timestamps "
        "with timezone [KB-008]. Which object and error code are you seeing?"
    )
