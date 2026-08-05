"""Load the supplied material into retrievable chunks.

Two sources, one chunk type:

* ``knowledge_base/*.md`` -- split on ``##`` headings so a passage is a coherent
  topic rather than an arbitrary character window. The frontmatter gives us the
  document ID and status.
* ``resolved_cases.json`` -- one chunk per case, flattened into prose so the
  bi-encoder and cross-encoder see natural text rather than JSON punctuation.

Passage IDs are derived from the heading slug (``KB-004#run-sequence``) rather
than from a chunk counter, so they stay stable if the corpus is re-chunked and
remain meaningful when they appear as a citation in an answer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import config
from .state import Chunk

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$", re.MULTILINE)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Extract the YAML-ish frontmatter without taking a YAML dependency.

    The supplied files use a flat ``key: value`` frontmatter, so a line parser
    is sufficient and keeps the dependency list short.
    """
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip("[]")
    return meta, raw[match.end() :]


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split markdown into ``(heading, text)`` pairs, keeping the preamble."""
    headings = list(_HEADING_RE.finditer(body))
    if not headings:
        return [("Overview", body.strip())]

    sections: list[tuple[str, str]] = []
    preamble = body[: headings[0].start()].strip()
    if preamble:
        sections.append(("Overview", preamble))

    for idx, match in enumerate(headings):
        title = match.group(2).strip()
        start = match.end()
        end = headings[idx + 1].start() if idx + 1 < len(headings) else len(body)
        text = body[start:end].strip()
        if not text:
            continue
        # A lone ``#`` document title carries no content of its own; its text is
        # already captured by the following ``##`` sections.
        if len(match.group(1)) == 1 and idx + 1 < len(headings):
            first_sub = headings[idx + 1].start()
            text = body[start:first_sub].strip()
            if not text:
                continue
        sections.append((title, text))
    return sections


def load_knowledge_base(kb_dir: Path | None = None) -> list[Chunk]:
    """Chunk every markdown document in the knowledge base directory."""
    kb_dir = kb_dir or config.KB_DIR
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        doc_id = meta.get("document_id") or path.stem.upper()
        doc_title = meta.get("title") or path.stem
        status = meta.get("status", "current")

        for heading, text in _split_sections(body):
            chunks.append(
                Chunk(
                    source_id=doc_id,
                    passage_id=f"{doc_id}#{_slugify(heading)}",
                    title=doc_title,
                    section=heading,
                    # The heading is prepended so the retrievers see the topic
                    # word even when the body never repeats it.
                    text=f"{doc_title} -- {heading}\n{text}",
                    origin="knowledge_base",
                    status=status,
                )
            )
    return chunks


def _case_to_text(case: dict) -> str:
    parts = [f"Resolved case {case['case_id']}: {case.get('title', '')}"]
    parts.append(f"Status: {case.get('status', 'unknown')}")
    if case.get("product_version"):
        parts.append(f"Product version: {case['product_version']}")
    if case.get("symptoms"):
        parts.append("Symptoms: " + "; ".join(case["symptoms"]))
    if case.get("resolution"):
        parts.append("Resolution: " + "; ".join(case["resolution"]))
    if case.get("important_limit"):
        parts.append(f"Important limit: {case['important_limit']}")
    if case.get("superseded_reason"):
        parts.append(f"Superseded because: {case['superseded_reason']}")
    if case.get("source_documents"):
        parts.append("Related documents: " + ", ".join(case["source_documents"]))
    return "\n".join(parts)


def load_resolved_cases(path: Path | None = None) -> list[Chunk]:
    """Turn each resolved case into a single chunk.

    Cases are small enough that splitting them would separate a symptom from its
    resolution, which is exactly the pairing retrieval needs to keep together.
    """
    path = path or config.RESOLVED_CASES_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for case in payload.get("cases", []):
        chunks.append(
            Chunk(
                source_id=case["case_id"],
                passage_id=f"{case['case_id']}#case",
                title=case.get("title", case["case_id"]),
                section="Resolved case",
                text=_case_to_text(case),
                origin="resolved_case",
                status=case.get("status", "resolved"),
                superseded_reason=case.get("superseded_reason"),
            )
        )
    return chunks


def load_corpus(
    kb_dir: Path | None = None,
    cases_path: Path | None = None,
) -> list[Chunk]:
    """The full retrievable corpus: knowledge base first, then resolved cases."""
    return load_knowledge_base(kb_dir) + load_resolved_cases(cases_path)


def load_sample_questions(path: Path | None = None) -> list[dict[str, str]]:
    path = path or config.SAMPLE_QUESTIONS_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("questions", [])
