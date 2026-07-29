#!/usr/bin/env python3
"""Judge final-answer accuracy using an OpenAI-compatible judge API.

This script evaluates model answers against gold answers and outputs verdicts.
It reads predictions from JSONL files and uses a LLM-as-a-judge to determine correctness.

Usage:
    python -m evaluation.eval_final_answer_accuracy \
        --model gpt-5.4-thinking --protocol atomic \
        --predictions-dir eval_results/atomic \
        --judge-model qwen3.5-397b-a17b \
        --judge-api openai-chat \
        --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
        --judge-ak-file dashscope_ak_file.txt
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
AGENTIC_DIR = SCRIPT_DIR.parent
PROMPTS_DIR = SCRIPT_DIR / "prompts"
RESULTS_DIR = SCRIPT_DIR / "results"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL file into list of dicts."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(obj)
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def truncate_middle(text: str, max_chars: int) -> str:
    """Truncate text in the middle."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n\n[... truncated ...]\n\n"
    keep = max(0, max_chars - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()


def build_judge_input(row: dict[str, Any], prompt_template: str, max_chars: int) -> dict[str, Any]:
    """Build a single judge request from a prediction row."""
    question = str(row.get("question") or "")
    gold_answer = str(row.get("gold_answer") or "")
    model_answer = "" if row.get("model_answer") is None else str(row.get("model_answer"))
    truncated_answer = truncate_middle(model_answer, max_chars)
    
    prompt = prompt_template.format(
        question=question,
        gold_answer=gold_answer,
        model_answer=truncated_answer,
    )
    
    return {
        "sample_id": row.get("task_id", "unknown"),
        "task_id": row.get("task_id", "unknown"),
        "question": question,
        "gold_answer": gold_answer,
        "model_answer": model_answer,
        "prompt_text": prompt,
    }


def run_judge(input_path: Path, output_path: Path, args: argparse.Namespace) -> None:
    """Run the judge API on input JSONL."""
    cmd = [
        args.python_bin,
        str(args.tool),
        "--input-jsonl", str(input_path),
        "--output-jsonl", str(output_path),
        "--prompt", "{{prompt_text}}",
        "--id-field", "sample_id",
        "--api", args.judge_api,
        "--model", args.judge_model,
        "--ak-file", str(args.judge_ak_file),
        "--max-tokens", str(args.max_tokens),
        "--concurrency", str(args.concurrency),
    ]
    if args.temperature is not None:
        cmd += ["--temperature", str(args.temperature)]
    if args.base_url:
        suffix = "/responses" if args.judge_api == "openai-responses" else "/chat/completions"
        cmd += ["--endpoint", args.base_url.rstrip("/") + suffix]
    
    print(f"[judge] Running judge on {output_path}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Judge failed with exit code {result.returncode}")


def parse_correct(response_text: str) -> tuple[bool | None, str]:
    """Parse yes/no verdict from judge response."""
    if not response_text:
        return None, ""
    match = re.search(r"<correct>\s*(yes|no|true|false)\s*</correct>", response_text, re.I)
    if match:
        value = match.group(1).lower()
        correct = value in {"yes", "true"}
        reason_match = re.search(r"<reason>\s*(.*?)\s*</reason>", response_text, re.I | re.S)
        reason = reason_match.group(1).strip() if reason_match else "No reason provided"
        return correct, reason
    
    # Fallback: first non-empty line
    first_line = next((line.strip() for line in response_text.splitlines() if line.strip()), "")
    normalized = first_line.lower().strip("abc|:, .")
    if normalized in {"yes", "true", "a", "1"}:
        return True, f"First line: {first_line}"
    if normalized in {"no", "false", "b", "c", "0", "incorrect"}:
        return False, f"First line: {first_line}"
    return None, f"Unparseable: {first_line}"


def summarize(verdicts_path: Path, out_summary: Path) -> dict[str, Any]:
    """Generate summary statistics from verdicts."""
    rows = read_jsonl(verdicts_path) if verdicts_path.is_file() else []
    verdicts = []
    correct_count = judged_count = parse_failed = 0
    
    for out in rows:
        response_text = str(out.get("response_text") or "")
        record = out.get("record", {}) if isinstance(out.get("record"), dict) else {}
        
        correct, reason = parse_correct(response_text)
        task_id = str(record.get("task_id") or out.get("task_id", "unknown"))
        
        verdict = {
            "task_id": task_id,
            "correct": correct,
            "reason": reason,
            "gold_answer": record.get("gold_answer", ""),
            "model_answer": record.get("model_answer", ""),
        }
        verdicts.append(verdict)
        
        if correct is None:
            parse_failed += 1
        else:
            judged_count += 1
            correct_count += int(correct)
    
    accuracy = (correct_count / judged_count) if judged_count else None
    summary = {
        "total_tasks": len(verdicts),
        "judged": judged_count,
        "correct": correct_count,
        "parse_failed": parse_failed,
        "accuracy": accuracy,
        "verdicts_path": str(verdicts_path),
    }
    
    detail_path = verdicts_path.with_name("verdicts_detail.jsonl")
    with detail_path.open("w", encoding="utf-8") as f:
        for v in verdicts:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    
    write_json(out_summary, summary)
    print(f"[summary] accuracy={accuracy:.4f} correct={correct_count}/{judged_count}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Model alias (e.g., gpt-5.4-thinking)")
    ap.add_argument("--protocol", required=True, choices=["tool", "code", "tool_search", "direct"])
    ap.add_argument("--predictions-dir", type=Path, required=True, help="Directory containing *_predictions.jsonl")
    ap.add_argument("--predict", type=str, help="Specific prediction filename (e.g., gpt-5.4-thinking_atomic_run_predictions.jsonl)")
    ap.add_argument("--prompt-file", type=Path, default=PROMPTS_DIR / "final_answer_judge.txt", help="Judge prompt template")
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--judge-api", required=True, choices=["openai-chat", "openai-responses", "anthropic-messages"])
    ap.add_argument("--base-url", default="", help="Judge API base URL")
    ap.add_argument("--judge-ak-file", type=Path, required=True)
    ap.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", "python"))
    ap.add_argument("--tool", type=Path, default=SCRIPT_DIR.parent / "tools" / "request_llm_tool.py")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--judge-max-chars", type=int, default=0, help="Max chars for model answer (0=disable)")
    args = ap.parse_args()
    
    prompt_template = args.prompt_file.read_text(encoding="utf-8")
    pred_name = args.predict or f"{args.model}_{args.protocol}_predictions.jsonl"
    pred_path = args.predictions_dir / pred_name
    
    if not pred_path.is_file():
        raise SystemExit(f"Predictions not found: {pred_path}")
    
    predictions = sorted(read_jsonl(pred_path), key=lambda r: str(r.get("task_id", "")))
    
    # Build judge inputs
    input_records = []
    for row in predictions:
        input_record = build_judge_input(row, prompt_template, args.judge_max_chars)
        input_record["record"] = row
        input_records.append(input_record)
    
    # Write judge input
    judge_label = f"{args.judge_model}".replace("/", "_")
    out_base = RESULTS_DIR / "accuracy" / judge_label / args.protocol / args.model
    out_base.mkdir(parents=True, exist_ok=True)
    judge_input = out_base / "judge_input.jsonl"
    with judge_input.open("w", encoding="utf-8") as f:
        for rec in input_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    
    # Run judge
    judge_output = out_base / "judge_raw.jsonl"
    run_judge(judge_input, judge_output, args)
    
    # Summarize
    out_summary = out_base / "summary.json"
    summarize(judge_output, out_summary)


if __name__ == "__main__":
    main()
