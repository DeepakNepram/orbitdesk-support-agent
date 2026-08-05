"""Deterministic citation attribution.

A 1.5B model asked to tag every sentence with ``[KB-002]`` complies perhaps
two thirds of the time, and when it does comply it sometimes tags a sentence
with a document that does not actually support it. Both failure modes are
avoidable, because the system already computes the thing a citation is
*supposed* to assert: the similarity between a claim and each evidence passage.

So citations are computed rather than trusted. Each untagged claim is matched
against the evidence sentences with the same embedding model and the same
similarity used by the grounding check; if the best match clears the threshold,
that passage's source ID is attached.

Two properties worth being explicit about:

* This never invents support. A claim with no sufficiently similar evidence
  sentence stays untagged, and the grounding check then fails it. Attribution
  cannot rescue an ungrounded answer.
* The model's own tags are left alone and still verified. If it wrote
  ``[KB-999]``, the citation check still rejects the answer, so hallucinated
  references remain a verification failure rather than something quietly
  patched over.
"""

from __future__ import annotations

import logging
import re

from . import config
from .state import Evidence
from .verification import CITATION_RE, is_claim, split_sentences, strip_citations

log = logging.getLogger("orbitdesk.attribution")

#: Sentence-ish spans. The class excludes newlines so that list items and
#: paragraphs are treated as separate spans and line structure survives.
_SPAN_RE = re.compile(r"[^.!?\n]+[.!?]*")


def attach_citations(
    registry,
    answer: str,
    evidence: list[Evidence],
    threshold: float | None = None,
) -> tuple[str, list[str]]:
    """Return ``(answer_with_citations, attached_source_ids)``."""
    if not answer.strip() or not evidence:
        return answer, []

    cutoff = config.CITATION_ATTACH_THRESHOLD if threshold is None else threshold

    evidence_sentences: list[str] = []
    evidence_owners: list[str] = []
    for item in evidence:
        for sentence in split_sentences(item.text):
            if len(sentence) >= config.MIN_EVIDENCE_SENTENCE_CHARS:
                evidence_sentences.append(sentence)
                evidence_owners.append(item.source_id)

    if not evidence_sentences:
        return answer, []

    spans = [
        (match.start(), match.end(), match.group(0))
        for match in _SPAN_RE.finditer(answer)
        if match.group(0).strip()
    ]

    targets = [
        (index, text)
        for index, (_, _, text) in enumerate(spans)
        if is_claim(text) and not CITATION_RE.search(text)
    ]

    # A clarification response can be entirely interrogative, so it offers no
    # claims to attribute -- yet it is still derived from a document (KB-006
    # lists exactly what to ask for) and the citation check will reject it if
    # it references nothing. Fall back to attributing questions too, so a
    # legitimate clarification carries the source it came from.
    if not targets and not CITATION_RE.search(answer):
        targets = [
            (index, text)
            for index, (_, _, text) in enumerate(spans)
            if len(text.strip()) >= config.MIN_CLAIM_CHARS
        ]

    if not targets:
        return answer, []

    claim_vecs = registry.embed([strip_citations(text) for _, text in targets])
    evidence_vecs = registry.embed(evidence_sentences)
    similarity = claim_vecs @ evidence_vecs.T
    best_index = similarity.argmax(axis=1)
    best_score = similarity.max(axis=1)

    insertions: dict[int, str] = {}
    attached: list[str] = []
    for row, (span_index, _) in enumerate(targets):
        if best_score[row] >= cutoff:
            source_id = evidence_owners[int(best_index[row])]
            insertions[span_index] = source_id
            attached.append(source_id)

    if not insertions:
        log.info("attribution: no claim cleared the %.2f threshold", cutoff)
        return answer, []

    rebuilt: list[str] = []
    cursor = 0
    for index, (_, end, _) in enumerate(spans):
        if index in insertions:
            rebuilt.append(answer[cursor:end].rstrip())
            rebuilt.append(f" [{insertions[index]}]")
            cursor = end
    rebuilt.append(answer[cursor:])

    log.info(
        "attribution: attached %d citation(s) %s",
        len(attached),
        sorted(set(attached)),
    )
    return "".join(rebuilt), attached
