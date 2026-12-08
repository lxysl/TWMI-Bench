#!/usr/bin/env python3
"""Judge final-answer accuracy for one model and protocol prediction file."""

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
PROMPTS_DIR = SCRIPT_DIR / "prompts"
EVAL_RESULTS_DIR = SCRIPT_DIR.parent / "eval_results"


def truncate_middle(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n\n[... model answer truncated for judge input ...]\n\n"
    keep = max(0, max_chars - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()


def build_input_record(
    row: dict[str, Any],
    prompt_template: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    task_id = row["task_id"]
    question = str(row.get("question") or "")
    gold_answer = str(row.get("gold_answer") or "")
    model_answer = str(row.get("model_answer") or "")
    judge_answer = truncate_middle(model_answer, args.judge_max_chars)
    return {
        "judge_schema_version": common.JUDGE_SCHEMA_VERSION,
        "sample_id": task_id,
        "task_id": task_id,
        "run_model": args.model,
        "protocol": args.protocol,
        "metric": "final_answer_accuracy",
        "category": common.category_from_prediction(row),
        "question": question,
        "gold_answer": gold_answer,
        "model_answer": model_answer,
        "has_prediction": bool(model_answer.strip()),
        "existing_exact_correct": row.get("correct"),
        "judge_model_answer_truncated": judge_answer != model_answer,
        "prompt_text": prompt_template.format(
            question=question,
            gold_answer=gold_answer,
            model_answer=judge_answer,
        ),
    }


def parse_correct(response_text: str) -> tuple[bool | None, str]:
    if not response_text:
        return None, ""
    match = re.search(
        r"<correct>\s*(yes|no|true|false|correct|incorrect|1|0)\s*</correct>",
        response_text,
        re.I,
    )
    correct: bool | None = None
    if match:
        correct = match.group(1).lower() in {"yes", "true", "correct", "1"}
    else:
        json_match = re.search(r"\{.*\}", response_text, re.S)
        if json_match:
            try:
                payload = json.loads(json_match.group(0))
                raw = payload.get("correct")
                if isinstance(raw, bool):
                    correct = raw
                elif isinstance(raw, (int, float)) and raw in (0, 1):
                    correct = bool(raw)
                elif isinstance(raw, str) and raw.lower() in {"yes", "no", "true", "false", "1", "0"}:
                    correct = raw.lower() in {"yes", "true", "1"}
            except json.JSONDecodeError:
                pass
    if correct is None:
        first_line = next((line.strip() for line in response_text.splitlines() if line.strip()), "")
        choice_match = re.fullmatch(r"(?:[ABC](?:\s+|[|,:-])*)?(yes|no|true|false|correct|incorrect|1|0)", first_line, re.I)
        if choice_match:
            correct = choice_match.group(1).lower() in {"yes", "true", "correct", "1"}
        elif re.fullmatch(r"A", first_line, re.I):
            correct = True
        elif re.fullmatch(r"[BC]", first_line, re.I):
            correct = False
    return correct, common.tagged_reason(response_text)


def summarize(
    verdicts_path: Path,
    records: list[dict[str, Any]],
    out_summary: Path,
    args: argparse.Namespace,
    prediction_path: Path,
) -> dict[str, Any]:
    outputs = common.index_judge_outputs(verdicts_path)
    details: list[dict[str, Any]] = []
    category_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"expected": 0, "responded": 0, "parsed": 0, "correct": 0}
    )
    responded = 0
    parsed = 0
    correct_count = 0
    missing_prediction = 0

    for record in records:
        output = outputs.get(record["sample_id"])
        output_schema_valid = bool(
            output
            and common.output_record(output).get("judge_schema_version") == common.JUDGE_SCHEMA_VERSION
        )
        response_text = str(output.get("response_text") or "") if output_schema_valid else ""
        correct, reason = parse_correct(response_text) if output_schema_valid else (None, "")
        category = record["category"]
        counts = category_counts[category]
        counts["expected"] += 1
        counts["responded"] += int(output_schema_valid)
        responded += int(output_schema_valid)
        if correct is not None:
            parsed += 1
            correct_count += int(correct)
            counts["parsed"] += 1
            counts["correct"] += int(correct)
        missing_prediction += int(not record["has_prediction"])
        details.append(
            {
                "task_id": record["task_id"],
                "category": category,
                "responded": output_schema_valid,
                "parsed": correct is not None,
                "correct": correct,
                "reason": reason,
                "gold_answer": record["gold_answer"],
                "model_answer": record["model_answer"],
                "has_prediction": record["has_prediction"],
                "existing_exact_correct": record["existing_exact_correct"],
            }
        )

    categories: dict[str, dict[str, Any]] = {}
    for category, counts in sorted(category_counts.items()):
        categories[category] = {
            **counts,
            "accuracy_parsed_only": common.safe_ratio(counts["correct"], counts["parsed"]),
            "accuracy_all_denominator": common.safe_ratio(counts["correct"], counts["expected"]),
        }

    expected = len(records)
    parsed_accuracy = common.safe_ratio(correct_count, parsed)
    all_accuracy = common.safe_ratio(correct_count, expected)
    detail_path = verdicts_path.with_name("verdicts_detail.jsonl")
    summary = {
        "metric": "final_answer_accuracy",
        "run_model": args.model,
        "protocol": args.protocol,
        "judge_model": args.judge_model,
        "judge_api": args.judge_api,
        "prediction_path": str(prediction_path),
        "input_path": str(verdicts_path.with_name("judge_input_v1.jsonl")),
        "verdicts_path": str(verdicts_path),
        "details_path": str(detail_path),
        "coverage": {
            "expected": expected,
            "requested": expected,
            "responded": responded,
            "parsed": parsed,
            "missing_or_unparsed": expected - parsed,
            "missing_prediction": missing_prediction,
        },
        "parsed_only": {
            "denominator": parsed,
            "correct": correct_count,
            "accuracy": parsed_accuracy,
        },
        "all_denominator": {
            "denominator": expected,
            "correct": correct_count,
            "missing_or_parse_failure_score": 0,
            "accuracy": all_accuracy,
        },
        "by_category": categories,
    }
    common.write_jsonl(detail_path, details)
    common.write_json(out_summary, summary)
    print(
        "[summary] "
        f"parsed_only={common.metric_text(parsed_accuracy)} "
        f"all={common.metric_text(all_accuracy)} parsed={parsed}/{expected}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--protocol",
        required=True,
        choices=["tool", "code", "tool-search", "tool_search", "direct"],
    )
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--predict", help="Explicit predictions filename")
    parser.add_argument("--prompt-file", type=Path, default=PROMPTS_DIR / "final_answer_judge.txt")
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-api", required=True, choices=common.JUDGE_APIS)
    parser.add_argument("--base-url", default="", help="Optional transport base URL")
    parser.add_argument("--judge-ak-file", type=Path, required=True)
    parser.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--tool", type=Path, default=SCRIPT_DIR.parent / "tools" / "request_llm_tool.py")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--judge-max-chars", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.protocol = common.normalize_protocol(args.protocol)
    pred_path = common.prediction_path(args.predictions_dir, args.model, args.protocol, args.predict)
    if not pred_path.is_file():
        raise SystemExit(f"Predictions not found: {pred_path}")
    if not args.prompt_file.is_file():
        raise SystemExit(f"Prompt file not found: {args.prompt_file}")
    predictions = common.select_predictions(
        common.read_jsonl(pred_path), task_id=args.task_id, limit=args.limit
    )
    prompt_template = args.prompt_file.read_text(encoding="utf-8")
    records = [build_input_record(row, prompt_template, args) for row in predictions]

    judge_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.judge_model).strip("_") or "judge"
    out_dir = EVAL_RESULTS_DIR / "judge_reference" / "final_answer" / judge_label / args.protocol / args.model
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
            temperature=args.temperature,
        )
    summarize(output_path, records, out_dir / "summary.json", args, pred_path)


if __name__ == "__main__":
    main()
