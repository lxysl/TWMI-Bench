#!/usr/bin/env python3
"""Evaluate code-protocol image-processing intent on a 0-3 scale."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

try:
    from . import eval_general_common as common
    from .eval_intent import summarize
except ImportError:
    import eval_general_common as common
    from eval_intent import summarize


SCRIPT_DIR = Path(__file__).resolve().parent
PROMPT_FILE = SCRIPT_DIR / "prompts" / "intent_score_general.txt"
EVAL_RESULTS_DIR = SCRIPT_DIR.parent / "eval_results"


def format_model_code(run_dir: Path, turns: list[tuple[int, str]]) -> str | None:
    if not turns:
        return "(The model wrote no image-processing code for this task.)"
    blocks: list[str] = []
    for turn, wrapped_code in turns:
        model_code = common.render_turn_code(run_dir, turn, wrapped_code)
        if model_code is None:
            return None
        blocks.append(f"===== Turn {turn} code (model-written portion) =====\n{model_code}")
    return "\n\n".join(blocks)


def build_prompt(
    *,
    question: str,
    gold_answer: str,
    reference: dict[str, Any],
    model_code: str,
    template: str,
) -> str:
    return template.format(
        question=question,
        gold_answer=gold_answer,
        reference_trace_formatted=common.format_reference_trace(reference),
        model_code_formatted=model_code,
        tool_names_with_short_desc=common.format_tool_list(),
    )


def assemble_records(
    predictions: list[dict[str, Any]],
    references: dict[str, dict[Any, dict[str, Any]]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    template = PROMPT_FILE.read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []
    expected: list[dict[str, Any]] = []

    for prediction in predictions:
        task_id = prediction["task_id"]
        expected_item = {
            "sample_id": task_id,
            "task_id": task_id,
            "category": common.category_from_prediction(prediction),
            "requested": False,
            "unrequested_reason": None,
        }
        expected.append(expected_item)

        has_prediction = prediction.get("has_prediction")
        if has_prediction is False or (has_prediction is None and not str(prediction.get("model_answer") or "").strip()):
            expected_item["unrequested_reason"] = "no_prediction"
            continue
        reference = common.reference_for_prediction(prediction, references)
        if not common.has_reference_steps(reference):
            expected_item["unrequested_reason"] = "no_reference_trace"
            continue
        run_dir = Path(str(prediction.get("run_dir") or ""))
        if not run_dir.is_dir():
            expected_item["unrequested_reason"] = "no_run_data"
            continue
        image_index = common.load_image_index(run_dir)
        if image_index is None:
            expected_item["unrequested_reason"] = "no_run_data"
            continue
        turns = common.list_code_turns(run_dir)
        model_code = format_model_code(run_dir, turns)
        if model_code is None:
            expected_item["unrequested_reason"] = "raw_model_code_unrecoverable"
            continue

        records.append(
            {
                "judge_schema_version": common.JUDGE_SCHEMA_VERSION,
                "sample_id": task_id,
                "task_id": task_id,
                "run_model": args.model,
                "protocol": "code",
                "metric": "intent",
                "category": expected_item["category"],
                "has_code": bool(turns),
                "prompt_text": build_prompt(
                    question=str(prediction.get("question") or ""),
                    gold_answer=str(prediction.get("gold_answer") or ""),
                    reference=reference,
                    model_code=model_code,
                    template=template,
                ),
                "images": common.original_images(run_dir, image_index),
            }
        )
        expected_item["requested"] = True

    return records, expected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol", default="code", choices=["code"])
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--predict", help="Explicit predictions filename")
    parser.add_argument("--reference-trace", type=Path, required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-api", required=True, choices=common.JUDGE_APIS)
    parser.add_argument("--base-url", default="", help="Optional transport base URL")
    parser.add_argument("--judge-ak-file", type=Path, required=True)
    parser.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--tool", type=Path, default=SCRIPT_DIR.parent / "tools" / "request_llm_tool.py")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_path = common.prediction_path(args.predictions_dir, args.model, args.protocol, args.predict)
    if not pred_path.is_file():
        raise SystemExit(f"Predictions not found: {pred_path}")
    if not args.reference_trace.is_file():
        raise SystemExit(f"Reference trace not found: {args.reference_trace}")

    predictions = common.select_predictions(
        common.read_jsonl(pred_path), task_id=args.task_id, limit=args.limit
    )
    references = common.load_reference_traces(args.reference_trace)
    records, expected = assemble_records(predictions, references, args)

    out_dir = EVAL_RESULTS_DIR / "judge_reference" / "code" / args.model / "intent"
    input_path = out_dir / "judge_input_v1.jsonl"
    output_path = out_dir / "judge_raw_v1.jsonl"
    common.write_jsonl(input_path, records)
    if records:
        common.run_judge(
            input_path=input_path,
            output_path=output_path,
            python_bin=args.python_bin,
            tool=args.tool,
            judge_api=args.judge_api,
            judge_model=args.judge_model,
            judge_ak_file=args.judge_ak_file,
            base_url=args.base_url,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            image_detail="high",
        )
    summarize(output_path, expected, records, out_dir / "summary.json")


if __name__ == "__main__":
    main()
