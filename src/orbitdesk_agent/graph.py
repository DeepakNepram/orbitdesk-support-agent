"""Graph construction and the public entry point.

Topology:

    START -> ingest -> triage
                         |
        +----------------+----------------+
        | out_of_scope                    | everything else
        v                                 v
      refuse                           retrieve
        |                                 |
        |                  +--------------+--------------+
        |                  | weak evidence               | usable evidence
        |                  v                             v
        |            weak_evidence                    generate
        |                  |                             |
        |                  |                             v
        |                  |                          verify <--------+
        |                  |                             |            |
        |                  |         +-------------------+--------+   | revise
        |                  |         | passed     | failed,       |   | (max 1)
        |                  |         |            | budget left   |   |
        |                  |         v            v               v   |
        |                  |     finalize      revise ------------+---+
        |                  |         ^            |
        |                  |         |            | budget exhausted
        |                  |         |            v
        +------------------+---------+------- safe_failure
                                     |
                                    END

Three conditional edges, one cycle (``revise -> verify``), and three
independent guards against that cycle running away:

1. ``route_after_verify`` allows at most ``MAX_REVISIONS`` rewrites.
2. ``traced`` halts any node exceeding ``MAX_NODE_VISITS``.
3. LangGraph's own ``recursion_limit`` caps total super-steps.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from . import config
from .models import LocalModelRegistry
from .nodes import (
    build_nodes,
    route_after_retrieve,
    route_after_triage,
    route_after_verify,
)
from .retrieval import Retriever
from .state import SupportState, new_state

log = logging.getLogger("orbitdesk.graph")


def build_graph(registry, retriever: Retriever | None = None):
    """Wire and compile the graph for a given registry."""
    retriever = retriever if retriever is not None else Retriever(registry)
    nodes = build_nodes(registry, retriever)

    builder = StateGraph(SupportState)
    for name, fn in nodes.items():
        builder.add_node(name, fn)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "triage")

    # Conditional edge 1: safety route splits off before any retrieval happens.
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {"retrieve": "retrieve", "refuse": "refuse", "safe_failure": "safe_failure"},
    )

    # Conditional edge 2: evidence quality decides whether we may answer at all.
    builder.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "generate": "generate",
            "weak_evidence": "weak_evidence",
            "safe_failure": "safe_failure",
        },
    )

    builder.add_edge("generate", "verify")

    # Conditional edge 3: the retry path.
    builder.add_conditional_edges(
        "verify",
        route_after_verify,
        {"finalize": "finalize", "revise": "revise", "safe_failure": "safe_failure"},
    )

    # The one cycle in the graph.
    builder.add_edge("revise", "verify")

    for terminal in ("refuse", "weak_evidence", "safe_failure"):
        builder.add_edge(terminal, "finalize")
    builder.add_edge("finalize", END)

    return builder.compile()


class SupportAgent:
    """Convenience wrapper: owns the models, the retriever and the graph."""

    def __init__(
        self,
        registry=None,
        retriever: Retriever | None = None,
        *,
        device: str | None = None,
    ):
        self.registry = registry if registry is not None else LocalModelRegistry(device=device)
        self.retriever = retriever if retriever is not None else Retriever(self.registry)
        self.graph = build_graph(self.registry, self.retriever)

    def warmup(self) -> dict[str, Any]:
        """Load models and build the index before timing anything."""
        load_times = {}
        if hasattr(self.registry, "warmup"):
            load_times = self.registry.warmup()
        self.retriever.build_index()
        return load_times

    def answer(
        self,
        question: str,
        question_id: str = "AD-HOC",
        *,
        force_bad_draft: bool = False,
        force_bad_revision: bool = False,
    ) -> SupportState:
        """Run one question through the graph and return the final state."""
        initial = new_state(
            question,
            question_id,
            force_bad_draft=force_bad_draft,
            force_bad_revision=force_bad_revision,
        )
        log.info("=" * 60)
        log.info("question %s: %s", question_id, question[:90])

        final: SupportState = self.graph.invoke(
            initial,
            # Loop guard 3 of 3.
            config={"recursion_limit": config.RECURSION_LIMIT},
        )
        return final


MERMAID_SOURCE = """flowchart TD
    START([START]) --> ingest[ingest<br/><i>normalise, assign trace id</i>]
    ingest --> triage[triage<br/><i>rules override model label</i>]

    triage -->|out_of_scope| refuse[refuse<br/><i>deterministic, no model</i>]
    triage -->|answerable / clarification / escalation| retrieve[retrieve<br/><i>bi-encoder + cross-encoder</i>]

    retrieve -->|weak evidence| weak_evidence[weak_evidence<br/><i>ask, do not guess</i>]
    retrieve -->|usable evidence| generate[generate<br/><i>local LLM, evidence only</i>]

    generate --> verify[verify<br/><i>schema, citations,<br/>grounding, safe content</i>]

    verify -->|passed| finalize[finalize<br/><i>build + validate JSON</i>]
    verify -->|failed, budget left| revise[revise<br/><i>critique-driven rewrite</i>]
    verify -->|failed, budget spent| safe_failure[safe_failure<br/><i>refuse safely</i>]

    revise --> verify

    refuse --> finalize
    weak_evidence --> finalize
    safe_failure --> finalize
    finalize --> DONE([END])

    classDef deterministic fill:#e8f0fe,stroke:#3367d6,stroke-width:2px,color:#111
    classDef model fill:#fce8e6,stroke:#c5221f,stroke-width:2px,color:#111
    classDef hybrid fill:#fef7e0,stroke:#f9ab00,stroke-width:2px,color:#111

    class ingest,refuse,weak_evidence,safe_failure,finalize deterministic
    class generate,revise model
    class triage,retrieve,verify hybrid
"""
