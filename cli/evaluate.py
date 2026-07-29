"""Evaluate a single (model, protocol) run by delegating to evaluate_local_answers.py.

All four protocols produce the same `<run_dir>/<task_id>/{run_meta.json,model_answer.txt}`
layout (after the direct adapter), so one evaluator handles everything.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
AGENTIC_DIR = THIS_DIR.parent
sys.path.insert(0, str(AGENTIC_DIR))

from cli.registry import (  # noqa: E402
    DEFAULT_ENV_DIR,
    default_predictions_jsonl,
    default_run_dir,
    default_summary_json,
    list_supported,
    resolve_model,
    resolve_protocol,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=False, default="")
    ap.add_argument("--protocol", required=False, default="")
    ap.add_argument("--task-dir", type=Path, default=None,
                    help="Flat task dir used for the run (must match what cli.run consumed).")
    ap.add_argument("--runs-dir", type=Path, default=None,
                    help="Override per-task run dir (defaults to registry path).")
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--predictions-jsonl", type=Path, default=None)
    ap.add_argument("--list", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        print(list_supported())
        return
    if not args.model or not args.protocol:
        raise SystemExit("--model and --protocol are required")
    if args.task_dir is None:
        raise SystemExit("--task-dir is required")

    spec = resolve_model(args.model)
    proto = resolve_protocol(args.protocol)
    task_dir = args.task_dir.expanduser().resolve()

    runs_dir = (args.runs_dir.expanduser().resolve()
                if args.runs_dir is not None else default_run_dir(proto, spec))
    summary_json = (args.summary_json.expanduser().resolve()
                    if args.summary_json is not None else default_summary_json(proto, spec))
    predictions_jsonl = (args.predictions_jsonl.expanduser().resolve()
                         if args.predictions_jsonl is not None else default_predictions_jsonl(proto, spec))

    if not runs_dir.is_dir():
        raise SystemExit(f"runs_dir not found: {runs_dir}")

    python_bin = os.environ.get("PYTHON_BIN") or f"{DEFAULT_ENV_DIR}/bin/python"
    evaluator = AGENTIC_DIR / "evaluate_local_answers.py"
    cmd = [
        python_bin, str(evaluator),
        "--task_dir", str(task_dir),
        "--runs_dir", str(runs_dir),
        "--out_json", str(summary_json),
        "--out_jsonl", str(predictions_jsonl),
    ]
    print(f"[eval] model={spec.alias} protocol={proto.name}")
    print(f"[eval] runs_dir={runs_dir}")
    print(f"[eval] summary_json={summary_json}")
    print(f"[eval] predictions_jsonl={predictions_jsonl}")

    rc = subprocess.run(cmd, cwd=str(AGENTIC_DIR)).returncode
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
