#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import random
import re
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


from common_utils import ensure_dir, image_to_data_url, safe_name, utc_ts, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_JSONL = REPO_ROOT / "results/final/all_0427.jsonl"
DEFAULT_TASK_DIR = REPO_ROOT / "eval_results" / "twmi_tasks"
DEFAULT_EVAL_ROOT = REPO_ROOT / "eval_results" / "direct"

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_RE = re.compile(r"<code>.*?</code>", re.IGNORECASE | re.DOTALL)
_TOOL_LOG_RE = re.compile(r"<tool_log>.*?</tool_log>", re.IGNORECASE | re.DOTALL)
_XML_TAG_RE = re.compile(r"</?(?:answer|code|tool_log|think|body|html)>", re.IGNORECASE)
_OPTION_ANSWER_RE = re.compile(
    r"(?:final\s+answer|correct\s+answer|answer|option)\s*(?:is|:)?\s*([A-H])\b",
    re.IGNORECASE,
)
_STANDALONE_OPTION_RE = re.compile(r"^\s*([A-H])\s*(?:[.)、:：])?\s*$", re.IGNORECASE)
_OPTION_RE = re.compile(r"\b([A-H])\b", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"^[\s\"'`<>\[\]\(\)\.,;:!?]+|[\s\"'`<>\[\]\(\)\.,;:!?]+$")


@dataclass(frozen=True)
class DirectSample:
    row_index: int
    jsonl_source_line: int
    sample_id: str
    record: Dict[str, Any]
    prompt: str
    gold_answer: str
    image_paths: List[Path]


RequestFn = Callable[[DirectSample], Tuple[str, Dict[str, Any], Dict[str, Any]]]


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input_jsonl", type=str, default=str(DEFAULT_INPUT_JSONL))
    parser.add_argument("--task_dir", type=str, default="", help="TWMI-Bench prepared task root or one category dir")
    parser.add_argument("--sample_manifest", type=str, default="", help="Fixed local-task sample manifest JSON")
    parser.add_argument("--dataset_root", type=str, default=str(REPO_ROOT))
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--output_jsonl", type=str, default="")
    parser.add_argument("--summary_json", type=str, default="")
    parser.add_argument("--prompt_field", type=str, default="question_en")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_completion_tokens", type=int, default=12000)
    parser.add_argument("--max_image_pixels", type=int, default=8192 * 8192)
    parser.add_argument("--image_quality", type=int, default=95)
    parser.add_argument("--image_max_size_mb", type=float, default=3.5)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="Records to select before sharding; 0 = unlimited")
    parser.add_argument("--sample_per_category", type=int, default=0, help="Random local-task samples per category; 0 = all")
    parser.add_argument("--sample_seed", type=int, default=20260510)
    parser.add_argument("--sample_max_total", type=int, default=0, help="Cap sampled local tasks after category sampling")
    parser.add_argument("--max_tasks", type=int, default=0, help="New tasks to process; 0 = unlimited")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--task_delay", type=float, default=0.0)
    parser.add_argument("--sample_timeout_seconds", type=int, default=0, help="Wall-clock timeout per sample; 0 = disabled")
    parser.add_argument("--dry_run", action="store_true")


def default_paths(model_key: str) -> Tuple[Path, Path, Path]:
    run_slug = safe_name(model_key)
    eval_root = ensure_dir(DEFAULT_EVAL_ROOT)
    return (
        eval_root / f"{run_slug}_direct_run",
        eval_root / f"{run_slug}_direct_predictions.jsonl",
        eval_root / f"{run_slug}_direct_summary.json",
    )


def resolve_output_paths(args: argparse.Namespace, model_key: str) -> Tuple[Path, Path, Path]:
    default_out_dir, default_output_jsonl, default_summary_json = default_paths(model_key)
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else default_out_dir
    output_jsonl = (
        Path(args.output_jsonl).expanduser().resolve()
        if args.output_jsonl
        else default_output_jsonl
    )
    summary_json = (
        Path(args.summary_json).expanduser().resolve()
        if args.summary_json
        else default_summary_json
    )
    return out_dir, output_jsonl, summary_json


def iter_jsonl(path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            data = json.loads(stripped)
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            yield line_no, data


def parse_path_tokens(path: str) -> List[str]:
    tokens: List[str] = []
    for chunk in path.split("."):
        parts = re.findall(r"[^\[\]]+|\[\d+\]", chunk)
        for part in parts:
            if part.startswith("[") and part.endswith("]"):
                tokens.append(part[1:-1])
            else:
                tokens.append(part)
    return [token for token in tokens if token]


def resolve_record_value(record: Dict[str, Any], path: str) -> Any:
    current: Any = record
    for token in parse_path_tokens(path):
        if isinstance(current, dict):
            if token not in current:
                raise KeyError(path)
            current = current[token]
            continue
        if isinstance(current, list):
            index = int(token)
            current = current[index]
            continue
        raise KeyError(path)
    return current


def first_present(record: Dict[str, Any], paths: Iterable[str]) -> Any:
    for path in paths:
        try:
            value = resolve_record_value(record, path)
        except Exception:
            continue
        if value not in (None, "", []):
            return value
    return None


def resolve_image(raw_path: str, dataset_root: Path) -> Path:
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        resolved = p.resolve()
    else:
        resolved = (dataset_root / p).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Image file not found: {resolved}")
    return resolved


def sample_id_for(row_index: int, jsonl_source_line: int) -> str:
    return f"line_{jsonl_source_line:06d}_row_{row_index:06d}"


def local_task_sample_id(task: Dict[str, Any], task_path: Path, category: str) -> str:
    # Per-task run subdir name. evaluate_local_answers.py keys results by
    # `task_path.stem`, so we use the same here so all four protocols share
    # one evaluator. Filenames in a flat task_dir are unique by construction
    # (see prepare_local_tasks.py / cli/prepare.py), so dropping the
    # `<category>__` prefix is safe.
    return safe_name(task_path.stem, max_len=120)


def local_task_to_sample(
    *,
    task_path: Path,
    row_index: int,
    dataset_root: Path,
    prompt_field: str,
    category_override: str = "",
) -> DirectSample:
    task = json.loads(task_path.read_text(encoding="utf-8"))
    if not isinstance(task, dict):
        raise ValueError(f"Expected JSON object in {task_path}")
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    category = category_override or str(task.get("category") or metadata.get("category") or task_path.parent.name)

    prompt = first_present(
        task,
        [
            prompt_field,
            "metadata.question_en",
            "question_en",
            "metadata.question",
            "question",
        ],
    )
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Missing prompt in local task: {task_path}")

    raw_images = first_present(
        task,
        [
            "input.image_list",
            "input.images",
            "image_list",
            "images",
            "metadata.image_list",
            "metadata.images",
        ],
    )
    if not isinstance(raw_images, list) or not raw_images:
        raise ValueError(f"Missing non-empty image list in local task: {task_path}")

    gold = first_present(
        task,
        [
            "gold_answer",
            "metadata.answer_en",
            "answer_en",
            "metadata.answer",
            "answer",
        ],
    )
    record = dict(task)
    record["_direct_task_path"] = str(task_path)
    record["_direct_category"] = category

    return DirectSample(
        row_index=row_index,
        jsonl_source_line=row_index + 1,
        sample_id=local_task_sample_id(task, task_path, category),
        record=record,
        prompt=prompt.strip(),
        gold_answer=str(gold or "").strip(),
        image_paths=[resolve_image(str(item), dataset_root) for item in raw_images],
    )


def category_dirs(task_dir: Path) -> List[Path]:
    if any(p.is_file() and p.suffix == ".json" and not p.name.startswith("_") for p in task_dir.iterdir()):
        return [task_dir]
    return sorted(p for p in task_dir.iterdir() if p.is_dir())


def task_paths_for_category(category_dir: Path) -> List[Path]:
    return sorted(p for p in category_dir.glob("*.json") if not p.name.startswith("_"))


def load_manifest_samples(args: argparse.Namespace, dataset_root: Path) -> List[DirectSample]:
    manifest_path = Path(args.sample_manifest).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("items"), list):
        raise ValueError(f"Invalid sample manifest: {manifest_path}")

    samples: List[DirectSample] = []
    for row_index, item in enumerate(manifest["items"]):
        if not isinstance(item, dict) or not item.get("task_path"):
            raise ValueError(f"Invalid manifest item #{row_index}: {item!r}")
        task_path = Path(str(item["task_path"])).expanduser()
        if not task_path.is_absolute():
            task_path = (manifest_path.parent / task_path).resolve()
        category = str(item.get("category") or task_path.parent.name)
        samples.append(
            local_task_to_sample(
                task_path=task_path.resolve(),
                row_index=row_index,
                dataset_root=dataset_root,
                prompt_field=args.prompt_field,
                category_override=category,
            )
        )
    return samples


def load_local_task_samples(args: argparse.Namespace, dataset_root: Path) -> List[DirectSample]:
    task_dir = Path(args.task_dir).expanduser().resolve()
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Task dir not found: {task_dir}")

    rng = random.Random(args.sample_seed)
    selected_paths: List[Tuple[str, Path]] = []
    for cat_dir in category_dirs(task_dir):
        paths = task_paths_for_category(cat_dir)
        if not paths:
            continue
        if args.sample_per_category > 0:
            paths = rng.sample(paths, k=min(args.sample_per_category, len(paths)))
            paths = sorted(paths)
        category = cat_dir.name
        selected_paths.extend((category, path) for path in paths)

    if args.sample_max_total > 0 and len(selected_paths) > args.sample_max_total:
        selected_paths = rng.sample(selected_paths, k=args.sample_max_total)
        selected_paths = sorted(selected_paths, key=lambda item: (item[0], item[1].name))

    if args.limit > 0:
        selected_paths = selected_paths[: args.limit]

    return [
        local_task_to_sample(
            task_path=task_path,
            row_index=row_index,
            dataset_root=dataset_root,
            prompt_field=args.prompt_field,
            category_override=category,
        )
        for row_index, (category, task_path) in enumerate(selected_paths)
    ]


def apply_selection_args(samples: List[DirectSample], args: argparse.Namespace) -> List[DirectSample]:
    if args.start_index:
        samples = samples[args.start_index :]
    if args.limit > 0 and not args.task_dir and not args.sample_manifest:
        samples = samples[: args.limit]

    if args.num_shards > 1:
        total = len(samples)
        shard_size = (total + args.num_shards - 1) // args.num_shards
        start = args.shard * shard_size
        end = min(start + shard_size, total)
        samples = samples[start:end]
        print(f"[Shard {args.shard}/{args.num_shards}] Samples {start}-{end - 1} ({len(samples)} samples)")

    return samples


def load_samples(args: argparse.Namespace) -> List[DirectSample]:
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    if args.start_index < 0:
        raise ValueError("--start_index must be >= 0")
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if args.shard < 0 or args.shard >= args.num_shards:
        raise ValueError("--shard must satisfy 0 <= shard < num_shards")

    if args.sample_manifest:
        return apply_selection_args(load_manifest_samples(args, dataset_root), args)
    if args.task_dir:
        return apply_selection_args(load_local_task_samples(args, dataset_root), args)

    input_jsonl = Path(args.input_jsonl).expanduser().resolve()
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")

    selected: List[DirectSample] = []
    for row_index, (line_no, record) in enumerate(iter_jsonl(input_jsonl)):
        if row_index < args.start_index:
            continue
        prompt_value = first_present(record, [args.prompt_field])
        prompt = str(prompt_value or "").strip()
        if not prompt:
            raise ValueError(f"Missing prompt field {args.prompt_field!r} at {input_jsonl}:{line_no}")
        raw_images = record.get("image_list")
        if not isinstance(raw_images, list) or not raw_images:
            raise ValueError(f"Missing non-empty image_list at {input_jsonl}:{line_no}")
        image_paths = [resolve_image(str(item), dataset_root) for item in raw_images]
        gold = str(record.get("answer_en") or record.get("answer") or "").strip()
        selected.append(
            DirectSample(
                row_index=row_index,
                jsonl_source_line=line_no,
                sample_id=sample_id_for(row_index, line_no),
                record=record,
                prompt=prompt,
                gold_answer=gold,
                image_paths=image_paths,
            )
        )
        if args.limit > 0 and len(selected) >= args.limit:
            break

    return apply_selection_args(selected, args)


def build_user_content(
    sample: DirectSample,
    *,
    max_image_pixels: int,
    image_quality: int,
    image_max_size_mb: float,
) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []
    for idx, image_path in enumerate(sample.image_paths, start=1):
        content.append({"type": "text", "text": f"[Image {idx}]"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": image_to_data_url(
                        image_path,
                        max_pixels=max_image_pixels,
                        quality=image_quality,
                        max_size_mb=image_max_size_mb,
                    )
                },
            }
        )
    content.append({"type": "text", "text": sample.prompt})
    return content


def build_history_text(sample: DirectSample) -> str:
    image_lines = [f"[Image {idx}: {path.name}]" for idx, path in enumerate(sample.image_paths, start=1)]
    return "\n".join(image_lines + ["", sample.prompt]).strip()


def clean_final_answer(text: str) -> str:
    cleaned = _THINK_RE.sub(" ", text or "")
    cleaned = _CODE_RE.sub(" ", cleaned)
    cleaned = _TOOL_LOG_RE.sub(" ", cleaned)
    cleaned = _XML_TAG_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()

    option_match = _OPTION_ANSWER_RE.search(cleaned)
    if option_match:
        return option_match.group(1).upper()
    standalone = _STANDALONE_OPTION_RE.match(cleaned)
    if standalone:
        return standalone.group(1).upper()
    return cleaned


def _clean_eval_text(text: str) -> str:
    return _SPACE_RE.sub(" ", _XML_TAG_RE.sub(" ", text or "")).strip()


def _normalize_eval_text(text: str) -> str:
    text = _clean_eval_text(text).lower()
    text = _PUNCT_RE.sub("", text)
    return _SPACE_RE.sub(" ", text).strip()


def _extract_option(text: str) -> Optional[str]:
    match = _OPTION_RE.search(_clean_eval_text(text).upper())
    return match.group(1) if match else None


def is_correct(gold: str, pred: str) -> bool:
    gold_clean = _clean_eval_text(gold)
    pred_clean = _clean_eval_text(pred)
    gold_option = _extract_option(gold_clean)
    if gold_option and len(_normalize_eval_text(gold_clean)) <= 2:
        return _extract_option(pred_clean) == gold_option
    gold_norm = _normalize_eval_text(gold_clean)
    pred_norm = _normalize_eval_text(pred_clean)
    if not gold_norm or not pred_norm:
        return False
    return pred_norm == gold_norm or pred_norm in gold_norm or gold_norm in pred_norm


def extract_chat_response_text(resp: Any) -> str:
    choices = getattr(resp, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", "") if message is not None else ""
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            texts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            return "\n".join(texts).strip()
    return ""


def extract_usage(resp: Any) -> Dict[str, int]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


def image_index(sample: DirectSample) -> List[Dict[str, Any]]:
    return [
        {"index": idx - 1, "label": f"original input image {idx}", "path": str(path)}
        for idx, path in enumerate(sample.image_paths, start=1)
    ]


def run_dir_is_complete(run_dir: Path) -> bool:
    return (run_dir / "run_meta.json").is_file() and (run_dir / "model_answer.txt").is_file()


def write_success_outputs(
    *,
    sample: DirectSample,
    run_dir: Path,
    model: str,
    driver: str,
    prompt_field: str,
    raw_response: str,
    model_answer: str,
    usage: Dict[str, Any],
    request_meta: Dict[str, Any],
    started_at: str,
    duration_seconds: float,
) -> Dict[str, Any]:
    ensure_dir(run_dir)
    (run_dir / "raw_model_output.txt").write_text(raw_response, encoding="utf-8")
    (run_dir / "model_answer.txt").write_text(model_answer, encoding="utf-8")
    write_json(run_dir / "image_index.json", image_index(sample))

    conversation = {
        "task_id": sample.sample_id,
        "images": image_index(sample),
        "messages": [
            {"role": "user", "content": build_history_text(sample)},
            {"role": "assistant", "content": raw_response},
        ],
        "final_answer": model_answer,
    }
    write_json(run_dir / "conversation.json", conversation)

    run_meta = {
        "task_id": sample.sample_id,
        "mode": "direct",
        "driver": driver,
        "model": model,
        "reasoning_effort": request_meta.get("reasoning_effort"),
        "jsonl_source_line": sample.jsonl_source_line,
        "row_index": sample.row_index,
        "source_file": sample.record.get("source_file"),
        "record_source_line": sample.record.get("source_line"),
        "prompt_field": prompt_field,
        "question": sample.prompt,
        "gold_answer": sample.gold_answer,
        "model_answer": model_answer,
        "correct": is_correct(sample.gold_answer, model_answer),
        "requested_at": started_at,
        "duration_seconds": round(duration_seconds, 3),
        "usage": usage,
        "request": request_meta,
        "paths": {
            "run_dir": str(run_dir),
            "images": [str(path) for path in sample.image_paths],
        },
        "record": sample.record,
    }
    write_json(run_dir / "run_meta.json", run_meta)
    return run_meta


def prediction_from_run(sample: DirectSample, run_dir: Path) -> Optional[Dict[str, Any]]:
    meta_path = run_dir / "run_meta.json"
    answer_path = run_dir / "model_answer.txt"
    if not meta_path.is_file() or not answer_path.is_file():
        return None
    try:
        run_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    model_answer = answer_path.read_text(encoding="utf-8").strip()
    raw_path = run_dir / "raw_model_output.txt"
    raw_response = raw_path.read_text(encoding="utf-8").strip() if raw_path.is_file() else ""
    task_id = str(sample.record.get("task_id") or sample.sample_id)
    return {
        "task_id": task_id,
        "source_line": sample.jsonl_source_line,
        "row_index": sample.row_index,
        "sample_id": sample.sample_id,
        "task_file": sample.record.get("_direct_task_path"),
        "source_file": sample.record.get("source_file"),
        "record_source_line": sample.record.get("source_line"),
        "model": run_meta.get("model"),
        "driver": run_meta.get("driver"),
        "requested_at": run_meta.get("requested_at"),
        "duration_seconds": run_meta.get("duration_seconds"),
        "image_inputs": [str(path) for path in sample.image_paths],
        "question": sample.prompt,
        "gold_answer": sample.gold_answer,
        "response_text": raw_response,
        "model_answer": model_answer,
        "has_prediction": bool(model_answer),
        "correct": is_correct(sample.gold_answer, model_answer),
        "run_dir": str(run_dir),
        "record": sample.record,
    }


def error_path_for(output_jsonl: Path) -> Path:
    return output_jsonl.with_name(f"{output_jsonl.stem}.errors{output_jsonl.suffix or '.jsonl'}")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_error(
    *,
    error_jsonl: Path,
    sample: DirectSample,
    model: str,
    driver: str,
    error: BaseException,
) -> None:
    append_jsonl(
        error_jsonl,
        {
            "source_line": sample.jsonl_source_line,
            "row_index": sample.row_index,
            "sample_id": sample.sample_id,
            "model": model,
            "driver": driver,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "record": sample.record,
        },
    )


def request_with_process_timeout(
    request_one: RequestFn,
    sample: DirectSample,
    timeout_seconds: int,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    ctx = mp.get_context("fork")
    result_queue = ctx.Queue(maxsize=1)

    def target() -> None:
        try:
            result_queue.put(("ok", request_one(sample)))
        except BaseException as exc:
            result_queue.put(("err", type(exc).__name__, str(exc), traceback.format_exc()))

    proc = ctx.Process(target=target, daemon=True)
    proc.start()
    proc.join(timeout_seconds)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise TimeoutError(f"sample timed out after {timeout_seconds}s")

    try:
        result = result_queue.get_nowait()
    except queue.Empty as exc:
        raise RuntimeError(f"request process exited without result (exit_code={proc.exitcode})") from exc

    if result[0] == "ok":
        return result[1]
    raise RuntimeError(f"{result[1]}: {result[2]}\n{result[3]}")


def write_aggregate_outputs(
    *,
    samples: List[DirectSample],
    out_dir: Path,
    output_jsonl: Path,
    summary_json: Path,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    for sample in samples:
        row = prediction_from_run(sample, out_dir / sample.sample_id)
        if row is None:
            missing.append(sample.sample_id)
        else:
            rows.append(row)

    ensure_dir(output_jsonl.parent)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = len(samples)
    answered = [row for row in rows if row.get("model_answer")]
    correct = [row for row in rows if row.get("correct")]
    summary = {
        "out_dir": str(out_dir),
        "output_jsonl": str(output_jsonl),
        "total_selected": total,
        "completed": len(rows),
        "answered": len(answered),
        "correct": len(correct),
        "accuracy_all_selected": len(correct) / total if total else 0.0,
        "accuracy_completed": len(correct) / len(rows) if rows else 0.0,
        "accuracy_answered": len(correct) / len(answered) if answered else 0.0,
        "missing_predictions": missing,
    }
    write_json(summary_json, {"summary": summary, "predictions": rows})
    return summary


def print_dry_run_summary(sample: DirectSample, *, model: str, driver: str) -> None:
    preview = {
        "sample_id": sample.sample_id,
        "source_line": sample.jsonl_source_line,
        "model": model,
        "driver": driver,
        "prompt": sample.prompt,
        "gold_answer": sample.gold_answer,
        "image_inputs": [str(path) for path in sample.image_paths],
    }
    print(json.dumps(preview, ensure_ascii=False, indent=2))


def run_direct_batch(
    *,
    samples: List[DirectSample],
    args: argparse.Namespace,
    out_dir: Path,
    output_jsonl: Path,
    summary_json: Path,
    model: str,
    driver: str,
    request_one: RequestFn,
) -> Dict[str, Any]:
    ensure_dir(out_dir)
    error_jsonl = error_path_for(output_jsonl)
    processed = 0
    skipped = 0
    failed = 0

    def alarm_handler(signum: int, frame: Any) -> None:
        raise TimeoutError(f"sample timed out after {args.sample_timeout_seconds}s")

    use_process_timeout = args.sample_timeout_seconds > 0 and "api" in driver.lower()

    for idx, sample in enumerate(samples):
        if args.max_tasks > 0 and processed >= args.max_tasks:
            print(f"[LIMIT] Reached max_tasks={args.max_tasks}, stopping")
            break

        run_dir = out_dir / sample.sample_id
        if args.skip_existing and run_dir_is_complete(run_dir):
            skipped += 1
            print(f"[SKIP] {sample.sample_id} (already completed)")
            continue

        started_at = utc_ts()
        start = time.time()
        try:
            if use_process_timeout:
                raw_response, usage, request_meta = request_with_process_timeout(
                    request_one,
                    sample,
                    args.sample_timeout_seconds,
                )
            else:
                old_handler = None
                if args.sample_timeout_seconds > 0:
                    old_handler = signal.signal(signal.SIGALRM, alarm_handler)
                    signal.alarm(args.sample_timeout_seconds)
                try:
                    raw_response, usage, request_meta = request_one(sample)
                finally:
                    if args.sample_timeout_seconds > 0:
                        signal.alarm(0)
                        if old_handler is not None:
                            signal.signal(signal.SIGALRM, old_handler)
            answer = clean_final_answer(raw_response)
            write_success_outputs(
                sample=sample,
                run_dir=run_dir,
                model=model,
                driver=driver,
                prompt_field=args.prompt_field,
                raw_response=raw_response,
                model_answer=answer,
                usage=usage,
                request_meta=request_meta,
                started_at=started_at,
                duration_seconds=time.time() - start,
            )
            processed += 1
            print(f"[OK] {sample.sample_id} answer={answer[:120]}")
        except Exception as exc:
            failed += 1
            print(f"[ERR] {sample.sample_id}: {exc}")
            write_error(error_jsonl=error_jsonl, sample=sample, model=model, driver=driver, error=exc)

        if idx < len(samples) - 1 and args.task_delay > 0:
            time.sleep(args.task_delay)

    summary = write_aggregate_outputs(
        samples=samples,
        out_dir=out_dir,
        output_jsonl=output_jsonl,
        summary_json=summary_json,
    )
    print("\n=== Summary ===")
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")
    print(f"Completed: {summary['completed']}")
    print(f"Output: {out_dir}")
    print(f"Predictions: {output_jsonl}")
    print(f"Summary: {summary_json}")
    return summary
