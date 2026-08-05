"""Execution tracing for the graph.

Every node is wrapped by ``traced``, which does three jobs that would otherwise
be copy-pasted into ten node bodies:

* appends to the execution trace (``node_log``, ``route_log``) so the logs show
  exactly which nodes ran and in what order;
* accumulates per-node wall-clock time, which is where the latency figures in
  the README come from;
* enforces the per-node visit ceiling, the innermost of the three loop guards.

Because the trace lives in the shared state rather than in a global, a run is
fully reconstructable from its final state object alone.
"""

from __future__ import annotations

import functools
import logging
import sys
import time
from typing import Any, Callable

from . import config
from .state import NodeVisit, SupportState

log = logging.getLogger("orbitdesk.graph")

NodeFn = Callable[[SupportState], dict[str, Any]]


def configure_logging(verbose: bool = True) -> None:
    """Send a readable node-by-node trace to stderr."""
    level = logging.INFO if verbose else logging.WARNING
    root = logging.getLogger("orbitdesk")
    root.setLevel(level)
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("  %(name)-22s | %(message)s"))
    root.addHandler(handler)
    root.propagate = False


def traced(name: str) -> Callable[[NodeFn], NodeFn]:
    """Wrap a node so it records itself in the shared state."""

    def decorator(fn: NodeFn) -> NodeFn:
        @functools.wraps(fn)
        def wrapper(state: SupportState) -> dict[str, Any]:
            visit_counts = dict(state.get("visit_counts", {}))
            visit_counts[name] = visit_counts.get(name, 0) + 1

            node_log = list(state.get("node_log", []))
            route_log = list(state.get("route_log", []))
            timings = dict(state.get("timings", {}))

            # Loop guard 1 of 3: no node may run more times than the ceiling.
            # Reaching this means a routing predicate is wrong, so the run is
            # stopped and handed to the safe-failure path rather than spun.
            if visit_counts[name] > config.MAX_NODE_VISITS:
                reason = (
                    f"node '{name}' exceeded the {config.MAX_NODE_VISITS}-visit "
                    "ceiling; halting to prevent an infinite loop"
                )
                log.error(reason)
                route_log.append(f"{name}:HALTED")
                return {
                    "visit_counts": visit_counts,
                    "route_log": route_log,
                    "node_log": node_log,
                    "halted_reason": reason,
                }

            log.info("-> %s (visit %d)", name, visit_counts[name])
            start = time.perf_counter()
            update = fn(state) or {}
            duration_ms = (time.perf_counter() - start) * 1000.0

            note = update.pop("_note", "")
            node_log.append(
                NodeVisit(
                    order=len(node_log) + 1,
                    node=name,
                    duration_ms=round(duration_ms, 2),
                    note=note,
                )
            )
            route_log.append(name)
            timings[name] = round(timings.get(name, 0.0) + duration_ms, 2)

            log.info("   %s done in %.0f ms%s", name, duration_ms, f" - {note}" if note else "")

            update.update(
                node_log=node_log,
                route_log=route_log,
                visit_counts=visit_counts,
                timings=timings,
            )
            return update

        return wrapper

    return decorator


def format_trace(state: SupportState) -> str:
    """Render the execution trace as a table for the CLI and sample outputs."""
    rows = state.get("node_log", []) or []
    if not rows:
        return "(no nodes executed)"

    lines = [
        f"{'#':>2}  {'node':<16} {'ms':>8}  note",
        f"{'-' * 2}  {'-' * 16} {'-' * 8}  {'-' * 40}",
    ]
    for visit in rows:
        lines.append(
            f"{visit.order:>2}  {visit.node:<16} {visit.duration_ms:>8.1f}  {visit.note}"
        )
    total = sum(v.duration_ms for v in rows)
    lines.append(f"{'-' * 2}  {'-' * 16} {'-' * 8}")
    lines.append(f"    {'TOTAL':<16} {total:>8.1f} ms")
    return "\n".join(lines)
