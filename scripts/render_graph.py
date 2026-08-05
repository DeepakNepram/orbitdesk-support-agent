"""Render the graph diagram.

Produces three artefacts in ``docs/``:

* ``graph.mmd``   - the annotated Mermaid source (colour-coded by whether a node
                    is deterministic code, model reasoning, or a mix).
* ``graph.png``   - that source rendered to PNG, for the submission.
* ``graph_generated_from_code.png`` - the topology LangGraph reports for the
  *compiled* graph. This one is not hand-written, so it is evidence that the
  annotated diagram matches the wiring that actually executes.

Rendering uses mermaid.ink and therefore needs network access. It is a
documentation step only -- the agent itself never needs it.

Usage:
    python scripts/render_graph.py
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import httpx  # noqa: E402

from orbitdesk_agent.graph import MERMAID_SOURCE, build_graph  # noqa: E402

DOCS = ROOT / "docs"
MERMAID_INK = "https://mermaid.ink/img/{payload}?type=png&bgColor=white"


class _NullRegistry:
    """Enough of the ModelRegistry protocol to compile a graph, nothing more."""

    def embed(self, texts):
        raise NotImplementedError

    def rerank(self, query, passages):
        raise NotImplementedError

    def generate(self, messages, max_new_tokens):
        raise NotImplementedError

    def describe(self):
        return {}


def render_mermaid(source: str, destination: Path) -> bool:
    payload = base64.urlsafe_b64encode(source.encode("utf-8")).decode("ascii")
    url = MERMAID_INK.format(payload=payload)
    try:
        response = httpx.get(url, timeout=60.0, follow_redirects=True)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        print(f"  ! could not reach mermaid.ink: {exc}", file=sys.stderr)
        return False

    destination.write_bytes(response.content)
    print(f"  wrote {destination} ({len(response.content):,} bytes)")
    return True


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)

    source_path = DOCS / "graph.mmd"
    source_path.write_text(MERMAID_SOURCE, encoding="utf-8")
    print(f"  wrote {source_path}")

    ok = render_mermaid(MERMAID_SOURCE, DOCS / "graph.png")

    # The compiled graph's own view of itself.
    from orbitdesk_agent.retrieval import Retriever

    graph = build_graph(_NullRegistry(), Retriever(_NullRegistry(), []))
    generated = graph.get_graph().draw_mermaid()
    (DOCS / "graph_generated_from_code.mmd").write_text(generated, encoding="utf-8")
    print(f"  wrote {DOCS / 'graph_generated_from_code.mmd'}")
    ok = render_mermaid(generated, DOCS / "graph_generated_from_code.png") and ok

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
