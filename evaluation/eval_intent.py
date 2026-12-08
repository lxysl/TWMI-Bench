#!/usr/bin/env python3
"""Evaluate tool/tool-search trajectory intent on a 0-3 scale."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

try:
    from . import eval_general_common as common
except ImportError:
    import eval_general_common as common


SCRIPT_DIR = Path(__file__).resolve().parent
PROMPT_FILE = SCRIPT_DIR / "prompts" / "intent_score.txt"
EVAL_RESULTS_DIR = SCRIPT_DIR.parent / "eval_results"


def parse_score(response_text: str) -> tuple[int | None, str]:
    matches = re.findall(r"<score>\s*(\d+)\s*</score>", response_text or "", re.I)
    if matches:
        score = int(matches[-1])
        if 0 <= score <= 3:
            return score, common.tagged_reason(response_text)
    return None, common.tagged_reason(response_text)


def build_prompt(
    *,
    question: str,
    gold_answer: str,
    reference: dict[str, Any],
    tool_use_list: list[dict[str, Any]],
    template: str,
) -> str:
    return template.format(
        question=question,
        gold_answer=gold_answer,
        reference_trace_formatted=common.format_reference_trace(reference),
        model_trace_formatted=common.format_model_trace(tool_use_list),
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
        tool_use_list = common.load_tool_use_list(run_dir)
        image_index = common.load_image_index(run_dir)
        if tool_use_list is None or image_index is None:
            expected_item["unrequested_reason"] = "no_run_data"
            continue

        question = str(prediction.get("question") or "")
        gold_answer = str(prediction.get("gold_answer") or "")
        records.append(
            {
                "judge_schema_version": common.JUDGE_SCHEMA_VERSION,
                "sample_id": task_id,
                "task_id": task_id,
                "run_model": args.model,
                "protocol": args.protocol,
                "metric": "intent",
                "category": expected_item["category"],
                "prompt_text": build_prompt(
                    question=question,
                    gold_answer=gold_answer,
                    reference=reference,
                    tool_use_list=tool_use_list,
                    template=template,
                ),
                "images": common.original_images(run_dir, image_index),
            }
        )
        expected_item["requested"] = True

    return records, expected


def summarize(
    verdicts_path: Path,
    expected: list[dict[str, Any]],
    records: list[dict[str, Any]],
    out_summary: Path,
) -> dict[str, Any]:
    outputs = common.index_judge_outputs(verdicts_path)
    requested = {record["sample_id"] for record in records}
    details: list[dict[str, Any]] = []
    score_sum = 0
    responded = 0
    parsed = 0

    for item in expected:
        output = outputs.get(item["sample_id"])
        output_schema_valid = bool(
            output
            and common.output_record(output).get("judge_schema_version") == common.JUDGE_SCHEMA_VERSION
        )
        response_text = str(output.get("response_text") or "") if output_schema_valid else ""
        score, reason = parse_score(response_text) if output_schema_valid else (None, "")
        responded += int(output_schema_valid)
        if score is not None:
            parsed += 1
            score_sum += score
        details.append(
            {
                "task_id": item["task_id"],
                "category": item["category"],
                "requested": item["sample_id"] in requested,
                "responded": output_schema_valid,
                "parsed": score is not None,
                "unrequested_reason": item["unrequested_reason"],
                "intent_score": score,
                "reason": reason,
            }
        )

    expected_count = len(expected)
    parsed_mean = common.safe_ratio(score_sum, parsed)
    all_mean = common.safe_ratio(score_sum, expected_count)
    summary = {
        "metric": "intent",
        "score_range": [0, 3],
        "coverage": {
            "expected": expected_count,
            "requested": len(requested),
            "responded": responded,
            "parsed": parsed,
            "missing_or_unparsed": expected_count - parsed,
        },
        "parsed_only": {
            "denominator": parsed,
            "mean_intent_score": parsed_mean,
            "normalized_mean": (parsed_mean / 3.0) if parsed_mean is not None else None,
        },
        "all_denominator": {
            "denominator": expected_count,
            "missing_or_parse_failure_score": 0,
            "mean_intent_score": all_mean,
            "normalized_mean": (all_mean / 3.0) if all_mean is not None else None,
        },
        "verdicts_path": str(verdicts_path),
    }
    common.write_jsonl(verdicts_path.with_name("intent_verdicts_detail.jsonl"), details)
    common.write_json(out_summary, summary)
    print(
        "[summary] "
        f"parsed_only={common.metric_text(parsed_mean, 3)}/3 "
        f"all={common.metric_text(all_mean, 3)}/3 "
        f"parsed={parsed}/{expected_count}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol", required=True, choices=["tool", "tool-search", "tool_search"])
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
    args.protocol = common.normalize_protocol(args.protocol)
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

    out_dir = EVAL_RESULTS_DIR / "judge_reference" / args.protocol / args.model / "intent"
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
