#!/usr/bin/env python3
"""Evaluate each code-protocol image-processing round for correctness."""

from __future__ import annotations

import argparse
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
PROMPT_FILE = SCRIPT_DIR / "prompts" / "correctness_perturn_general.txt"
EVAL_RESULTS_DIR = SCRIPT_DIR.parent / "eval_results"


def parse_score(response_text: str) -> tuple[int | None, str]:
    matches = re.findall(r"<score>\s*(\d+)\s*</score>", response_text or "", re.I)
    if matches:
        score = int(matches[-1])
        if score in (0, 1):
            return score, common.tagged_reason(response_text)
    return None, common.tagged_reason(response_text)


def truncate_inputs(candidates: list[dict[str, Any]], max_generated: int) -> tuple[list[dict[str, Any]], bool]:
    if max_generated <= 0:
        return candidates, False
    generated = [candidate for candidate in candidates if not common.is_original(candidate["entry"])]
    if len(generated) <= max_generated:
        return candidates, False
    kept_positions = {candidate["pos"] for candidate in generated[-max_generated:]}
    kept = [
        candidate
        for candidate in candidates
        if common.is_original(candidate["entry"]) or candidate["pos"] in kept_positions
    ]
    return kept, True


def format_op_hints(histogram: dict[str, int]) -> str:
    if not histogram:
        return "(none detected)"
    return ", ".join(
        f"{operation}×{count}"
        for operation, count in sorted(histogram.items(), key=lambda item: (-item[1], item[0]))
    )


def build_prompt(
    *,
    question: str,
    gold_answer: str,
    turn: int,
    turn_code: str,
    operation_histogram: dict[str, int],
    inputs: list[dict[str, Any]],
    inputs_truncated: bool,
    outputs: list[dict[str, Any]],
    outputs_truncated: bool,
    total_outputs: int,
    round_index: int,
    total_rounds: int,
    template: str,
) -> str:
    manifest: list[str] = []
    image_position = 0
    for candidate in inputs:
        manifest.append(
            f"[{common.col_label(image_position)}] Input (available before this round) — "
            f"image_index={candidate['index']} ({candidate.get('label', '')})"
        )
        image_position += 1
    if inputs_truncated:
        manifest.append("(Note: some earlier generated inputs were truncated for cost.)")
    for candidate in outputs:
        manifest.append(
            f"[{common.col_label(image_position)}] Output of THIS round — "
            f"image_index={candidate['index']} ({candidate.get('label', '')})"
        )
        image_position += 1
    if outputs_truncated:
        manifest.append(
            f"(Note: this round produced {total_outputs} outputs; showing {len(outputs)} of them.)"
        )
    return template.format(
        question=question,
        gold_answer=gold_answer,
        round_index=round_index,
        total_rounds=total_rounds,
        turn=turn,
        op_hints=format_op_hints(operation_histogram),
        turn_code=turn_code,
        image_manifest="\n".join(manifest),
        tool_names_with_short_desc=common.format_tool_list(),
    )


def assemble_records(
    predictions: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    template = PROMPT_FILE.read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []
    expected_turns: list[dict[str, Any]] = []
    task_inventory: list[dict[str, Any]] = []

    for prediction in predictions:
        task_id = prediction["task_id"]
        inventory = {"task_id": task_id, "expected_turns": 0, "status": "ok"}
        task_inventory.append(inventory)
        run_dir = Path(str(prediction.get("run_dir") or ""))
        if not run_dir.is_dir():
            inventory["status"] = "no_run_data"
            continue
        image_index = common.load_image_index(run_dir)
        if image_index is None:
            inventory["status"] = "no_run_data"
            continue
        resolved = common.resolve_image_index(run_dir, image_index)
        generated = [
            item
            for item in resolved
            if not common.is_original(item["entry"]) and common.gen_turn_of(item["entry"]) is not None
        ]
        if not generated:
            inventory["status"] = "no_generated_images"
            continue

        generated_by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in generated:
            turn = common.gen_turn_of(item["entry"])
            if turn is not None:
                generated_by_turn[turn].append(item)
        turns = sorted(generated_by_turn)
        inventory["expected_turns"] = len(turns)
        operation_histograms = common.load_ophist_by_turn(run_dir)
        question = str(prediction.get("question") or "")
        gold_answer = str(prediction.get("gold_answer") or "")
        category = common.category_from_prediction(prediction)

        for round_index, turn in enumerate(turns, start=1):
            sample_id = f"{task_id}__turn{turn}"
            expected = {
                "sample_id": sample_id,
                "task_id": task_id,
                "turn_num": turn,
                "round_index": round_index,
                "category": category,
                "requested": False,
                "unrequested_reason": None,
            }
            expected_turns.append(expected)
            wrapped_code = common.load_turn_code(run_dir, turn)
            if wrapped_code is None:
                expected["unrequested_reason"] = "missing_code_file"
                continue
            turn_code = common.render_turn_code(run_dir, turn, wrapped_code)
            if turn_code is None:
                expected["unrequested_reason"] = "raw_model_code_unrecoverable"
                continue

            inputs = [
                item
                for item in resolved
                if common.is_original(item["entry"])
                or (
                    common.gen_turn_of(item["entry"]) is not None
                    and common.gen_turn_of(item["entry"]) < turn
                )
            ]
            inputs, inputs_truncated = truncate_inputs(inputs, args.max_candidate_inputs)
            outputs, outputs_truncated = common.sample_evenly(
                generated_by_turn[turn], args.max_output_images
            )
            records.append(
                {
                    "judge_schema_version": common.JUDGE_SCHEMA_VERSION,
                    "sample_id": sample_id,
                    "task_id": task_id,
                    "run_model": args.model,
                    "protocol": "code",
                    "metric": "correctness",
                    "turn_num": turn,
                    "round_index": round_index,
                    "total_rounds": len(turns),
                    "category": category,
                    "prompt_text": build_prompt(
                        question=question,
                        gold_answer=gold_answer,
                        turn=turn,
                        turn_code=turn_code,
                        operation_histogram=operation_histograms.get(turn, {}),
                        inputs=inputs,
                        inputs_truncated=inputs_truncated,
                        outputs=outputs,
                        outputs_truncated=outputs_truncated,
                        total_outputs=len(generated_by_turn[turn]),
                        round_index=round_index,
                        total_rounds=len(turns),
                        template=template,
                    ),
                    "images": [item["path"] for item in inputs + outputs],
                }
            )
            expected["requested"] = True

    return records, expected_turns, task_inventory


def summarize(
    verdicts_path: Path,
    records: list[dict[str, Any]],
    expected_turns: list[dict[str, Any]],
    task_inventory: list[dict[str, Any]],
    out_summary: Path,
) -> dict[str, Any]:
    outputs = common.index_judge_outputs(verdicts_path)
    requested = {record["sample_id"] for record in records}
    per_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    correct_sum = 0
    responded = 0
    parsed = 0

    for expected in expected_turns:
        output = outputs.get(expected["sample_id"])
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
        per_task[expected["task_id"]].append(
            {
                "turn_num": expected["turn_num"],
                "round_index": expected["round_index"],
                "requested": expected["sample_id"] in requested,
                "responded": output_schema_valid,
                "parsed": score is not None,
                "unrequested_reason": expected["unrequested_reason"],
                "score": score,
                "reason": reason,
            }
        )

    task_details: list[dict[str, Any]] = []
    inventory_by_id = {item["task_id"]: item for item in task_inventory}
    for task_id in sorted(inventory_by_id):
        turns = sorted(per_task.get(task_id, []), key=lambda item: item["round_index"])
        parsed_turns = [turn for turn in turns if turn["score"] is not None]
        task_correct = sum(int(turn["score"]) for turn in parsed_turns)
        expected_count = int(inventory_by_id[task_id]["expected_turns"])
        task_details.append(
            {
                **inventory_by_id[task_id],
                "requested_turns": sum(int(turn["requested"]) for turn in turns),
                "responded_turns": sum(int(turn["responded"]) for turn in turns),
                "parsed_turns": len(parsed_turns),
                "correct_turns": task_correct,
                "correctness_parsed_only": common.safe_ratio(task_correct, len(parsed_turns)),
                "correctness_all_denominator": common.safe_ratio(task_correct, expected_count),
                "turns": turns,
            }
        )

    expected_count = len(expected_turns)
    parsed_accuracy = common.safe_ratio(correct_sum, parsed)
    all_accuracy = common.safe_ratio(correct_sum, expected_count)
    summary = {
        "metric": "turn_correctness",
        "score_range": [0, 1],
        "coverage": {
            "expected_tasks": len(task_inventory),
            "tasks_with_expected_turns": sum(item["expected_turns"] > 0 for item in task_inventory),
            "expected_turns": expected_count,
            "requested_turns": len(requested),
            "responded_turns": responded,
            "parsed_turns": parsed,
            "missing_or_unparsed_turns": expected_count - parsed,
        },
        "parsed_only": {
            "denominator": parsed,
            "correct_turns": correct_sum,
            "turn_correctness": parsed_accuracy,
        },
        "all_denominator": {
            "denominator": expected_count,
            "correct_turns": correct_sum,
            "missing_or_parse_failure_score": 0,
            "turn_correctness": all_accuracy,
        },
        "verdicts_path": str(verdicts_path),
    }
    common.write_jsonl(verdicts_path.with_name("correctness_verdicts_detail.jsonl"), task_details)
    common.write_json(out_summary, summary)
    print(
        "[summary] "
        f"parsed_only={common.metric_text(parsed_accuracy)} "
        f"all={common.metric_text(all_accuracy)} parsed={parsed}/{expected_count}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol", default="code", choices=["code"])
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
    parser.add_argument("--max-candidate-inputs", type=int, default=10)
    parser.add_argument("--max-output-images", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_path = common.prediction_path(args.predictions_dir, args.model, args.protocol, args.predict)
    if not pred_path.is_file():
        raise SystemExit(f"Predictions not found: {pred_path}")
    predictions = common.select_predictions(
        common.read_jsonl(pred_path), task_id=args.task_id, limit=args.limit
    )
    records, expected_turns, task_inventory = assemble_records(predictions, args)

    out_dir = EVAL_RESULTS_DIR / "judge_reference" / "code" / args.model / "correctness"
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
    summarize(output_path, records, expected_turns, task_inventory, out_dir / "summary.json")


if __name__ == "__main__":
    main()
