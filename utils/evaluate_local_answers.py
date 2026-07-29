#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from common_utils import read_json, write_json

OPTION_RE = re.compile(r"\b([A-H])\b", re.IGNORECASE)
TAG_RE = re.compile(r"</?answer>", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"^[\s\"'`<>\[\]\(\)\.,;:!?]+|[\s\"'`<>\[\]\(\)\.,;:!?]+$")


def clean_text(text: str) -> str:
    text = TAG_RE.sub(" ", text or "")
    text = SPACE_RE.sub(" ", text).strip()
    return text


def normalize_text(text: str) -> str:
    text = clean_text(text).lower()
    text = PUNCT_RE.sub("", text)
    return SPACE_RE.sub(" ", text).strip()


def extract_option(text: str) -> Optional[str]:
    cleaned = clean_text(text).upper()
    match = OPTION_RE.search(cleaned)
    return match.group(1) if match else None


def is_correct(gold: str, pred: str) -> bool:
    gold_clean = clean_text(gold)
    pred_clean = clean_text(pred)

    gold_option = extract_option(gold_clean)
    if gold_option and len(normalize_text(gold_clean)) <= 2:
        return extract_option(pred_clean) == gold_option

    gold_norm = normalize_text(gold_clean)
    pred_norm = normalize_text(pred_clean)
    if not pred_norm:
        return False
    return pred_norm == gold_norm or pred_norm in gold_norm or gold_norm in pred_norm


def load_prediction(run_dir: Path) -> Dict[str, Any]:
    answer_path = run_dir / "model_answer.txt"
    pred = answer_path.read_text(encoding="utf-8").strip() if answer_path.exists() else ""
    meta_path = run_dir / "run_meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    return {
        "prediction": pred,
        "run_meta": meta,
    }


def evaluate_task(task_path: Path, runs_dir: Path) -> Dict[str, Any]:
    task = read_json(task_path)
    run_dir = runs_dir / task_path.stem
    pred_info = load_prediction(run_dir)
    prediction = pred_info["prediction"]
    gold = str(task.get("gold_answer") or "").strip()
    correct = is_correct(gold, prediction)
    run_meta = pred_info["run_meta"]
    stats = run_meta.get("stats") or {}
    usage = run_meta.get("usage") or {}

    return {
        "task_id": task.get("task_id") or task_path.stem,
        "task_file": str(task_path),
        "run_dir": str(run_dir),
        "question": (task.get("metadata") or {}).get("question_en") or (task.get("metadata") or {}).get("question"),
        "gold_answer": gold,
        "model_answer": prediction,
        "correct": correct,
        "has_prediction": bool(prediction),
        "driver": run_meta.get("driver"),
        "tool_calls_total": stats.get("tool_calls_total", run_meta.get("effective_tool_calls")),
        "rounds": stats.get("rounds", usage.get("api_calls")),
        "usage": usage,
        "cost_summary": run_meta.get("cost_summary") or {},
        "warnings": run_meta.get("warnings") or [],
    }


def summarize(rows: List[Dict[str, Any]], runs_dir: Path, task_dir: Path) -> Dict[str, Any]:
    total = len(rows)
    answered_rows = [r for r in rows if r["has_prediction"]]
    correct_rows = [r for r in rows if r["correct"]]
    tool_calls = [r["tool_calls_total"] for r in rows if isinstance(r.get("tool_calls_total"), int)]
    rounds = [r["rounds"] for r in rows if isinstance(r.get("rounds"), int)]
    usage_totals = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    estimated_quota = 0
    billable_quota = 0
    newapi_quota = 0
    newapi_quota_rows = 0
    matched_calls = 0
    total_cost_calls = 0

    for row in rows:
        usage = row.get("usage") or {}
        for key in usage_totals:
            usage_totals[key] += int(usage.get(key, 0) or 0)

        cost_summary = row.get("cost_summary") or {}
        estimated_quota += int(cost_summary.get("estimated_newapi_quota", 0) or 0)
        billable_quota += int(cost_summary.get("billable_quota", cost_summary.get("estimated_newapi_quota", 0)) or 0)
        if cost_summary.get("newapi_quota") is not None:
            newapi_quota_rows += 1
            newapi_quota += int(cost_summary.get("newapi_quota", 0) or 0)
        matched_calls += int(cost_summary.get("newapi_log_matched_calls", 0) or 0)
        total_cost_calls += int(cost_summary.get("newapi_log_total_calls", 0) or 0)

    return {
        "task_dir": str(task_dir),
        "runs_dir": str(runs_dir),
        "total": total,
        "answered": len(answered_rows),
        "correct": len(correct_rows),
        "accuracy_all": len(correct_rows) / total if total else 0.0,
        "accuracy_answered": len(correct_rows) / len(answered_rows) if answered_rows else 0.0,
        "avg_tool_calls": sum(tool_calls) / len(tool_calls) if tool_calls else 0.0,
        "avg_rounds": sum(rounds) / len(rounds) if rounds else 0.0,
        "usage": usage_totals,
        "cost_summary": {
            "estimated_newapi_quota": estimated_quota,
            "billable_quota": billable_quota,
            "billable_quota_source": "estimated_or_partial",
            "newapi_quota": newapi_quota if newapi_quota_rows else None,
            "newapi_quota_rows": newapi_quota_rows,
            "newapi_log_matched_calls": matched_calls,
            "newapi_log_total_calls": total_cost_calls,
            "newapi_log_missing_calls": total_cost_calls - matched_calls,
        },
        "missing_predictions": [r["task_id"] for r in rows if not r["has_prediction"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_dir", required=True, help="Task JSON directory")
    ap.add_argument("--runs_dir", required=True, help="Run directory produced by Agentic-MME")
    ap.add_argument("--out_json", required=True, help="Summary JSON output path")
    ap.add_argument("--out_jsonl", required=True, help="Per-task prediction JSONL output path")
    args = ap.parse_args()

    task_dir = Path(args.task_dir).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    tasks = sorted(task_dir.glob("*.json"))

    rows = [evaluate_task(task_path, runs_dir) for task_path in tasks if not task_path.name.startswith("_")]
    summary = summarize(rows, runs_dir, task_dir)

    write_json(Path(args.out_json).resolve(), {"summary": summary, "tasks": rows})
    out_jsonl = Path(args.out_jsonl).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
