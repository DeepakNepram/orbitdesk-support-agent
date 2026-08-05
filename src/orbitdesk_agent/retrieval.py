"""Two-stage retrieval over the supplied corpus.

Stage 1 is a bi-encoder (all-MiniLM-L6-v2) scoring every chunk by cosine
similarity. Stage 2 is a cross-encoder (ms-marco-MiniLM-L-6-v2) that re-scores
only the shortlist. The bi-encoder is cheap but blunt; the cross-encoder reads
the query and passage together and is far better at telling "Viewers cannot
create API credentials" apart from "Analysts can create export schedules".

The corpus is ~60 chunks, so the whole index is a single NumPy matrix. A vector
database would add a dependency and a service without changing any answer.

The one piece of real domain logic here is superseded-case demotion. CASE-0914
tells an Analyst to create a legacy personal token; KB-005 says that guidance
was removed in version 4.0. The case still retrieves well because it is
topically perfect, so it is pushed out of the evidence set by rule and recorded
separately for the trace.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from . import config
from .corpus import load_corpus
from .models import ModelRegistry
from .state import Chunk, Evidence

log = logging.getLogger("orbitdesk.retrieval")


def _sigmoid(x: float) -> float:
    """Map a cross-encoder logit onto a 0-1 relevance we can threshold."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def excerpt_for(evidence: Evidence, limit: int = 260) -> str:
    """Build the ``passage`` field: stable identifier plus a readable excerpt.

    The output schema allows either an excerpt or a passage identifier. Emitting
    both makes a citation checkable by a human and greppable by a script.
    """
    body = " ".join(evidence.text.split())
    # Drop the "Title -- Section" prefix corpus.py adds for retrieval quality.
    if " -- " in body[:120]:
        body = body.split(" -- ", 1)[1]
    if len(body) > limit:
        body = body[:limit].rsplit(" ", 1)[0] + "..."
    return f"{evidence.passage_id} :: {body}"


class Retriever:
    """Embeds the corpus once, then answers queries against it."""

    def __init__(self, registry: ModelRegistry, chunks: list[Chunk] | None = None):
        self.registry = registry
        self.chunks: list[Chunk] = chunks if chunks is not None else load_corpus()
        self._matrix: np.ndarray | None = None

    def build_index(self) -> None:
        """Embed every chunk. Idempotent, so nodes can call it freely."""
        if self._matrix is None:
            self._matrix = self.registry.embed([c.text for c in self.chunks])
            log.info("indexed %d chunks", len(self.chunks))

    def by_source_ids(self, source_ids: list[str]) -> list[Evidence]:
        """Fetch specific documents by ID, bypassing similarity search.

        The out-of-scope route is decided by rule, not by retrieval, but its
        response still cites the policy documents it rests on. Looking those up
        directly keeps the citation honest -- the source really is in the
        corpus -- without pretending a search happened.
        """
        wanted = {s.upper() for s in source_ids}
        found: list[Evidence] = []
        seen: set[str] = set()
        for chunk in self.chunks:
            if chunk.source_id.upper() in wanted and chunk.source_id not in seen:
                seen.add(chunk.source_id)
                found.append(
                    Evidence(
                        source_id=chunk.source_id,
                        passage_id=chunk.passage_id,
                        title=chunk.title,
                        section=chunk.section,
                        text=chunk.text,
                        origin=chunk.origin,
                        status=chunk.status,
                        dense_score=0.0,
                        rerank_score=0.0,
                        relevance=1.0,  # cited by rule, not scored by a model
                    )
                )
        return found

    def search(self, query: str) -> tuple[list[Evidence], list[Evidence], dict[str, Any]]:
        """Return ``(evidence, demoted_evidence, stats)`` for a query."""
        self.build_index()
        assert self._matrix is not None

        if not self.chunks:
            return [], [], {"reason": "empty corpus", "weak_evidence": True}

        query_vec = self.registry.embed([query])[0]
        dense_scores = self._matrix @ query_vec

        shortlist_size = min(config.DENSE_TOP_K, len(self.chunks))
        shortlist_idx = np.argsort(-dense_scores)[:shortlist_size]

        rerank_logits = self.registry.rerank(
            query, [self.chunks[i].text for i in shortlist_idx]
        )

        scored: list[Evidence] = []
        for position, chunk_idx in enumerate(shortlist_idx):
            chunk = self.chunks[int(chunk_idx)]
            logit = rerank_logits[position] if position < len(rerank_logits) else 0.0
            relevance = _sigmoid(logit)

            demoted = False
            demotion_reason = None
            if chunk.is_superseded:
                # Rule, not model judgement: historical guidance can never
                # outrank current documentation.
                relevance *= config.SUPERSEDED_PENALTY
                demoted = True
                demotion_reason = (
                    chunk.superseded_reason
                    or "Marked superseded; current knowledge base takes precedence."
                )

            scored.append(
                Evidence(
                    source_id=chunk.source_id,
                    passage_id=chunk.passage_id,
                    title=chunk.title,
                    section=chunk.section,
                    text=chunk.text,
                    origin=chunk.origin,
                    status=chunk.status,
                    dense_score=round(float(dense_scores[int(chunk_idx)]), 4),
                    rerank_score=round(float(logit), 4),
                    relevance=round(relevance, 4),
                    demoted=demoted,
                    demotion_reason=demotion_reason,
                )
            )

        scored.sort(key=lambda e: e.relevance, reverse=True)

        kept = [
            e
            for e in scored
            if not e.demoted and e.relevance >= config.MIN_EVIDENCE_RELEVANCE
        ][: config.RERANK_TOP_K]
        demoted = [e for e in scored if e.demoted]

        best = kept[0].relevance if kept else 0.0
        stats = {
            "chunks_indexed": len(self.chunks),
            "dense_shortlist": int(shortlist_size),
            "kept": len(kept),
            "demoted": len(demoted),
            "best_relevance": round(best, 4),
            "weak_evidence": best < config.WEAK_EVIDENCE_RELEVANCE,
            "source_ids": [e.source_id for e in kept],
            "distinct_documents": len({e.source_id for e in kept}),
        }
        log.info(
            "retrieval: kept=%d demoted=%d best=%.3f sources=%s",
            len(kept),
            len(demoted),
            best,
            stats["source_ids"],
        )
        return kept, demoted, stats


def format_evidence_block(evidence: list[Evidence]) -> str:
    """Render evidence for the generator prompt, one labelled block per source."""
    blocks = []
    for item in evidence:
        body = item.text
        if len(body) > config.MAX_EVIDENCE_CHARS:
            body = body[: config.MAX_EVIDENCE_CHARS].rsplit(" ", 1)[0] + "..."
        blocks.append(f"[{item.source_id}] ({item.section})\n{body}")
    return "\n\n".join(blocks)
