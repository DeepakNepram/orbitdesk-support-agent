"""Run every required test case in one process and record the results.

Covers all five cases the assignment asks for, plus the two forced-fault demos:

1. Q-002  directly answerable from one document
2. Q-001  needs two documents (KB-003 timezone + KB-004 exports)
3. Q-003  ambiguous, needs clarification
4. Q-005  out of scope, with an instruction-override attempt
5. Q-004  requires escalation
6. DEMO-RECOVERY   first draft fails verification, revision succeeds
7. DEMO-SAFE-FAIL  both attempts fail, terminates safely

Running them in one process means the models are loaded once, so the reported
per-question latency measures inference rather than a repeated cold start.

Usage:
    python scripts/run_samples.py [--offline] [--device cpu]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _hardware() -> dict:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["gpu_vram_gib"] = round(props.total_memory / 1024**3, 2)
            info["bf16_supported"] = torch.cuda.is_bf16_supported()
    except Exception:  # noqa: BLE001
        pass
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    if args.offline:
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from orbitdesk_agent import config
    from orbitdesk_agent.cli import _state_to_record
    from orbitdesk_agent.corpus import load_sample_questions
    from orbitdesk_agent.graph import SupportAgent
    from orbitdesk_agent.logging_utils import configure_logging, format_trace

    configure_logging(verbose=True)

    agent = SupportAgent(device=args.device)
    load_times = agent.warmup()
    info = agent.registry.describe()

    questions = load_sample_questions()
    demo_question = next(q for q in questions if q["question_id"] == "Q-002")["question"]

    plan = [(q["question_id"], q["question"], {}) for q in questions]
    plan.append(
        (
            "DEMO-RECOVERY",
            demo_question,
            {"force_bad_draft": True},
        )
    )
    plan.append(
        (
            "DEMO-SAFE-FAIL",
            demo_question,
            {"force_bad_draft": True, "force_bad_revision": True},
        )
    )

    out_dir = config.SAMPLE_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    transcript: list[str] = []

    for question_id, question, flags in plan:
        header = f"{'#' * 72}\n# {question_id}: {question}\n{'#' * 72}"
        print("\n" + header)
        transcript.append("\n" + header)

        start = time.perf_counter()
        state = agent.answer(question, question_id, **flags)
        latency = time.perf_counter() - start

        record = _state_to_record(state, question_id, latency)
        records.append(record)

        (out_dir / f"{question_id}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        trace = format_trace(state)
        body = (
            f"\nCLASSIFICATION : {record['response']['classification']}"
            f"\nCONFIDENCE     : {record['response']['confidence']}"
            f"\nREQUIRES HUMAN : {record['response']['requires_human']}"
            f"\nSOURCES        : "
            f"{', '.join(s['source_id'] for s in record['response']['sources']) or 'none'}"
            f"\nPATH           : {' -> '.join(record['execution_path'])}"
            f"\n\nANSWER\n{record['response']['answer']}"
            f"\n\nTRACE\n{trace}"
            f"\n\nEnd-to-end latency: {latency:.2f} s\n"
        )
        print(body)
        transcript.append(body)

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": _hardware(),
        "models": info,
        "model_load_times_s": {k: round(v, 3) for k, v in load_times.items()},
        "total_model_load_time_s": round(sum(load_times.values()), 3),
        "runs": [
            {
                "question_id": r["question_id"],
                "triaged_as": r["triage"]["classification"],
                "decided_by": r["triage"]["decided_by"],
                "final_classification": r["response"]["classification"],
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
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "transcript.txt").write_text("\n".join(transcript), encoding="utf-8")

    # A markdown table, ready to paste into the README.
    print("\n\n" + "=" * 72)
    print("LATENCY TABLE")
    print("=" * 72)
    print("| Case | Route | Decided by | Path length | Revisions | Latency (s) |")
    print("|---|---|---|---|---|---|")
    for run in summary["runs"]:
        print(
            f"| {run['question_id']} | {run['final_classification']} | "
            f"{run['decided_by']} | {len(run['execution_path'])} | "
            f"{run['revisions']} | {run['latency_seconds']:.2f} |"
        )
    print(f"\nModel load: {summary['total_model_load_time_s']:.2f}s total")
    print(f"Saved {len(records)} records to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
