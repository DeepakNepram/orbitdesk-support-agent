"""Command-line interface.

    python -m orbitdesk_agent.cli --question "Can a Viewer create an API credential?"
    python -m orbitdesk_agent.cli --all-samples --save
    python -m orbitdesk_agent.cli --question "..." --force-bad-draft
    python -m orbitdesk_agent.cli --all-samples --offline

Prints both halves of the required output: a readable response and the
structured JSON, followed by the node-by-node execution trace.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="orbitdesk-agent",
        description="Local-first OrbitDesk support agent network.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--question", "-q", help="A single question to answer.")
    source.add_argument(
        "--all-samples",
        action="store_true",
        help="Run every question in data/sample_questions.json.",
    )

    parser.add_argument("--question-id", default="AD-HOC", help="ID used in saved output.")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device for the generator (default: auto).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force Hugging Face libraries to use only the local cache.",
    )
    parser.add_argument(
        "--force-bad-draft",
        action="store_true",
        help="Corrupt the first draft to demonstrate verification -> revise -> pass.",
    )
    parser.add_argument(
        "--force-bad-revision",
        action="store_true",
        help="Corrupt the revision too, to demonstrate the safe-failure path.",
    )
    parser.add_argument("--json-only", action="store_true", help="Print only the JSON.")
    parser.add_argument("--quiet", action="store_true", help="Suppress the node trace logs.")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Write results to sample_outputs/.",
    )
    return parser.parse_args(argv)


def _state_to_record(state: dict[str, Any], question_id: str, latency_s: float) -> dict[str, Any]:
    """Everything a reviewer needs to audit one run, in one JSON object."""
    verification = state.get("verification")
    return {
        "question_id": question_id,
        "question": state.get("question"),
        "trace_id": state.get("trace_id"),
        "response": state.get("response"),
        "latency_seconds": round(latency_s, 3),
        "triage": {
            "classification": state.get("triage_classification"),
            "final_classification": state.get("classification"),
            "decided_by": state.get("triage_source"),
            "rule_label": state.get("triage_rule_label"),
            "model_label": state.get("triage_model_label"),
            "signals": state.get("triage_signals"),
        },
        "retrieval": state.get("retrieval_stats"),
        "evidence": [e.to_dict() for e in state.get("evidence", [])],
        "demoted_evidence": [e.to_dict() for e in state.get("demoted_evidence", [])],
        "verification": verification.to_dict() if verification else None,
        "verification_history": state.get("verification_history", []),
        "revision_count": state.get("revision_count", 0),
        "halted_reason": state.get("halted_reason"),
        "execution_path": state.get("route_log", []),
        "node_timings_ms": state.get("timings", {}),
    }


def _print_result(state: dict[str, Any], args: argparse.Namespace, latency_s: float) -> None:
    from .logging_utils import format_trace
    from .schema import render_human

    response = state.get("response", {})

    if not args.json_only:
        print()
        print(render_human(response, state))
        print()

    print("-" * 72)
    print("STRUCTURED JSON")
    print("-" * 72)
    print(json.dumps(response, indent=2, ensure_ascii=False))

    if not args.json_only:
        print()
        print("-" * 72)
        print("EXECUTION TRACE")
        print("-" * 72)
        print(format_trace(state))
        print(f"\nEnd-to-end latency: {latency_s:.2f} s")

        demoted = state.get("demoted_evidence", [])
        if demoted:
            print()
            print("-" * 72)
            print("DEMOTED EVIDENCE (retrieved but excluded by rule)")
            print("-" * 72)
            for item in demoted:
                print(f"  {item.source_id} [{item.status}] relevance {item.relevance:.3f}")
                print(f"    {item.demotion_reason}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Must happen before transformers or sentence-transformers are imported,
    # which is why every model import in this package is lazy.
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        print("[offline mode] Hugging Face libraries restricted to the local cache.")

    from . import config
    from .corpus import load_sample_questions
    from .graph import SupportAgent
    from .logging_utils import configure_logging

    configure_logging(verbose=not args.quiet)

    print("Loading local models...", file=sys.stderr)
    agent = SupportAgent(device=args.device)
    load_times = agent.warmup()

    info = agent.registry.describe()
    print("\n" + "=" * 72)
    print("  LOCAL MODELS")
    print("=" * 72)
    for role in ("embedding", "reranker", "generator"):
        entry = info[role]
        print(
            f"  {role:<10} {entry['repo_id']}\n"
            f"             revision {entry['revision']}\n"
            f"             device {entry['device']}, loaded in {entry['load_time_s']:.2f}s"
        )
    if info["notes"]:
        for note in info["notes"]:
            print(f"  ! {note}")
    print(f"  offline mode: {info['offline_mode']}")
    print(f"  total model load time: {sum(load_times.values()):.2f}s")

    if args.all_samples:
        questions = load_sample_questions()
    else:
        questions = [{"question_id": args.question_id, "question": args.question}]

    records = []
    for item in questions:
        print("\n" + "#" * 72)
        print(f"# {item['question_id']}: {item['question']}")
        print("#" * 72)

        start = time.perf_counter()
        state = agent.answer(
            item["question"],
            item["question_id"],
            force_bad_draft=args.force_bad_draft,
            force_bad_revision=args.force_bad_revision,
        )
        latency = time.perf_counter() - start

        _print_result(state, args, latency)
        records.append(_state_to_record(state, item["question_id"], latency))

    if args.save:
        out_dir = config.SAMPLE_OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        for record in records:
            path = out_dir / f"{record['question_id']}.json"
            path.write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"\nsaved {path}")

        summary = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "models": info,
            "model_load_times_s": {k: round(v, 3) for k, v in load_times.items()},
            "runs": [
                {
                    "question_id": r["question_id"],
                    "classification": r["response"]["classification"],
                    "confidence": r["response"]["confidence"],
                    "requires_human": r["response"]["requires_human"],
                    "sources": [s["source_id"] for s in r["response"]["sources"]],
                    "execution_path": r["execution_path"],
                    "revisions": r["revision_count"],
                    "latency_seconds": r["latency_seconds"],
                }
                for r in records
            ],
        }
        summary_path = out_dir / "run_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"saved {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
