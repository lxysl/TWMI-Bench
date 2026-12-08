#!/usr/bin/env python3
"""Evaluate each tool/tool-search call for correctness on a 0/1 scale."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from . import eval_general_common as common
except ImportError:
    import eval_general_common as common


SCRIPT_DIR = Path(__file__).resolve().parent
PROMPT_FILE = SCRIPT_DIR / "prompts" / "toolcall_correctness.txt"
EVAL_RESULTS_DIR = SCRIPT_DIR.parent / "eval_results"


def parse_score(response_text: str) -> tuple[int | None, str]:
    matches = re.findall(r"<score>\s*(\d+)\s*</score>", response_text or "", re.I)
    if matches:
        score = int(matches[-1])
        if score in (0, 1):
            return score, common.tagged_reason(response_text)
    return None, common.tagged_reason(response_text)


def _source_description(
    input_indices: list[int],
    index_map: dict[Any, dict[str, Any]],
) -> tuple[str, str]:
    if not input_indices:
        return "?", "Unknown"
    descriptions = []
    for image_index in input_indices:
        item = index_map.get(image_index)
        kind = "Original" if item and common.is_original(item["entry"]) else "Tool-generated"
        descriptions.append(f"{kind} image {image_index}")
    return ", ".join(str(index) for index in input_indices), " + ".join(descriptions)


def _output_description(output: dict[str, Any]) -> str:
    ok = output.get("ok") is True or str(output.get("ok")).lower() == "true"
    if not ok:
        return f"FAILED: {output.get('error', 'unknown error')}"
    parts: list[str] = []
    if output.get("new_image_index") is not None:
        parts.append(f"Generated Image {output['new_image_index']}")
    if output.get("size"):
        parts.append(f"size {output['size']}")
    if output.get("message"):
        parts.append(str(output["message"]))
    if output.get("width") and output.get("new_image_index") is None:
        parts.append(f"Image dimensions: {output['width']}x{output.get('height', '?')}")
    return "; ".join(parts) if parts else "Success"


def build_prompt(
    *,
    question: str,
    gold_answer: str,
    tool_use_list: list[dict[str, Any]],
    entry: dict[str, Any],
    step_number: int,
    total_steps: int,
    index_map: dict[Any, dict[str, Any]],
    template: str,
) -> str:
    tool_name = str(entry.get("tool_name") or "?")
    arguments = entry.get("arguments") if isinstance(entry.get("arguments"), dict) else {}
    output = entry.get("output") if isinstance(entry.get("output"), dict) else {}
    input_indices = common.collect_input_image_indices(arguments)
    source_indices, source_description = _source_description(input_indices, index_map)
    return template.format(
        question=question,
        gold_answer=gold_answer,
        full_trajectory_text=common.format_model_trace(tool_use_list),
        step_index=step_number,
        total_steps=total_steps,
        tool_name=tool_name,
        arguments_json=json.dumps(arguments, ensure_ascii=False, indent=2),
        label=arguments.get("label", "(none)"),
        source_image_index=source_indices,
        source_description=source_description,
        output_description=_output_description(output),
        tool_description=common.TOOL_SHORT_DESC.get(tool_name, f"(No description for {tool_name})"),
    )


def assemble_records(
    predictions: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    template = PROMPT_FILE.read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []
    task_inventory: list[dict[str, Any]] = []

    for prediction in predictions:
        task_id = prediction["task_id"]
        inventory = {"task_id": task_id, "expected_steps": 0, "status": "ok"}
        task_inventory.append(inventory)
        run_dir = Path(str(prediction.get("run_dir") or ""))
        if not run_dir.is_dir():
            inventory["status"] = "no_run_data"
            continue
        tool_use_list = common.load_tool_use_list(run_dir)
        image_index = common.load_image_index(run_dir)
        if tool_use_list is None or image_index is None:
            inventory["status"] = "no_run_data"
            continue
        valid_entries = [
            (raw_index, entry)
            for raw_index, entry in enumerate(tool_use_list)
            if entry.get("tool_name") not in common.EXCLUDED_TOOLS
        ]
        if not valid_entries:
            inventory["status"] = "no_valid_steps"
            continue

        index_map = common.image_map(run_dir, image_index)
        question = str(prediction.get("question") or "")
        gold_answer = str(prediction.get("gold_answer") or "")
        category = common.category_from_prediction(prediction)
        inventory["expected_steps"] = len(valid_entries)

        for step_number, (raw_index, entry) in enumerate(valid_entries, start=1):
            sample_id = f"{task_id}__step{step_number}"
            records.append(
                {
                    "judge_schema_version": common.JUDGE_SCHEMA_VERSION,
                    "sample_id": sample_id,
                    "task_id": task_id,
                    "run_model": args.model,
                    "protocol": args.protocol,
                    "metric": "correctness",
                    "step_num": step_number,
                    "raw_step_index": raw_index,
                    "tool_name": entry.get("tool_name"),
                    "category": category,
                    "prompt_text": build_prompt(
                        question=question,
                        gold_answer=gold_answer,
                        tool_use_list=tool_use_list,
                        entry=entry,
                        step_number=step_number,
                        total_steps=len(valid_entries),
                        index_map=index_map,
                        template=template,
                    ),
                    "images": common.correctness_images(run_dir, index_map, entry),
                }
            )

    return records, task_inventory


def summarize(
    verdicts_path: Path,
    records: list[dict[str, Any]],
    task_inventory: list[dict[str, Any]],
    out_summary: Path,
) -> dict[str, Any]:
    outputs = common.index_judge_outputs(verdicts_path)
    per_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    correct_sum = 0
    responded = 0
    parsed = 0

    for record in records:
        output = outputs.get(record["sample_id"])
        output_schema_valid = bool(
            output
            and common.output_record(output).get("judge_schema_version") == common.JUDGE_SCHEMA_VERSION
        )
        response_text = str(output.get("response_text") or "") if output_schema_valid else ""
        score, reason = parse_score(response_text) if output_schema_valid else (None, "")
        responded += int(output_schema_valid)
        if score is not None:
            parsed += 1
            correct_sum += score
        per_task[record["task_id"]].append(
            {
                "step_num": record["step_num"],
                "raw_step_index": record["raw_step_index"],
                "tool_name": record["tool_name"],
                "responded": output_schema_valid,
                "parsed": score is not None,
                "score": score,
                "reason": reason,
            }
        )

    task_details: list[dict[str, Any]] = []
    inventory_by_id = {item["task_id"]: item for item in task_inventory}
    for task_id in sorted(inventory_by_id):
        steps = sorted(per_task.get(task_id, []), key=lambda item: item["step_num"])
        parsed_steps = [step for step in steps if step["score"] is not None]
        task_correct = sum(int(step["score"]) for step in parsed_steps)
        expected_steps = int(inventory_by_id[task_id]["expected_steps"])
        task_details.append(
            {
                **inventory_by_id[task_id],
                "responded_steps": sum(int(step["responded"]) for step in steps),
                "parsed_steps": len(parsed_steps),
                "correct_steps": task_correct,
                "correctness_parsed_only": common.safe_ratio(task_correct, len(parsed_steps)),
                "correctness_all_denominator": common.safe_ratio(task_correct, expected_steps),
                "steps": steps,
            }
        )

    expected_steps = len(records)
    parsed_accuracy = common.safe_ratio(correct_sum, parsed)
    all_accuracy = common.safe_ratio(correct_sum, expected_steps)
    summary = {
        "metric": "step_correctness",
        "score_range": [0, 1],
        "coverage": {
            "expected_tasks": len(task_inventory),
            "tasks_with_expected_steps": sum(item["expected_steps"] > 0 for item in task_inventory),
            "expected_steps": expected_steps,
            "requested_steps": expected_steps,
            "responded_steps": responded,
            "parsed_steps": parsed,
            "missing_or_unparsed_steps": expected_steps - parsed,
        },
        "parsed_only": {
            "denominator": parsed,
            "correct_steps": correct_sum,
            "step_correctness": parsed_accuracy,
        },
        "all_denominator": {
            "denominator": expected_steps,
            "correct_steps": correct_sum,
            "missing_or_parse_failure_score": 0,
            "step_correctness": all_accuracy,
        },
        "verdicts_path": str(verdicts_path),
    }
    common.write_jsonl(verdicts_path.with_name("correctness_verdicts_detail.jsonl"), task_details)
    common.write_json(out_summary, summary)
    print(
        "[summary] "
        f"parsed_only={common.metric_text(parsed_accuracy)} "
        f"all={common.metric_text(all_accuracy)} parsed={parsed}/{expected_steps}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol", required=True, choices=["tool", "tool-search", "tool_search"])
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--predict", help="Explicit predictions filename")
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
    predictions = common.select_predictions(
        common.read_jsonl(pred_path), task_id=args.task_id, limit=args.limit
    )
    records, task_inventory = assemble_records(predictions, args)

    out_dir = EVAL_RESULTS_DIR / "judge_reference" / args.protocol / args.model / "correctness"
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
    summarize(output_path, records, task_inventory, out_dir / "summary.json")


if __name__ == "__main__":
    main()
