"""Build (or refresh) the flat task directory shared by all 4 protocols.

Three modes:
  * Default — flatten `<source>/<category>/*.json` into `<task_dir>/*.json`,
    rewriting prompts via `prepare_local_tasks.build_prompt`. Idempotent unless
    `--force` is passed.
  * `--source <final.jsonl>` — build one task JSON per row of the released
    dataset exported from Hugging Face (`export_dataset.py`), keeping the
    release `task_id` and `category`. Image paths stay relative to the export
    directory, which is passed to `cli.run` as `--dataset-root`.
  * `--retry-from <run_dir>` — write a *subset* task_dir containing only the
    tasks that are missing/failed in the given run_dir. Failure detection:
    a task is failed if `<run_dir>/<task_id>/model_answer.txt` is missing or
    empty.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Iterable, List

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "utils"))

from common_utils import ensure_dir, write_json  # noqa: E402
from prepare_local_tasks import build_prompt  # noqa: E402

from cli.registry import REPO_ROOT as REGISTRY_ROOT  # noqa: E402

DEFAULT_SOURCE = REGISTRY_ROOT / "benchmarks" / "twmi_en_tasks"
DEFAULT_TASK_DIR = REGISTRY_ROOT / "eval_results" / "twmi_tasks"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                    help="Exported release `final.jsonl`, a source dir with `<category>/<task>.json` layout, "
                         "OR an existing flat task_dir when used with --retry-from.")
    ap.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR,
                    help="Destination flat task_dir.")
    ap.add_argument("--force", action="store_true",
                    help="Rebuild even if a manifest already exists.")
    ap.add_argument("--retry-from", type=Path, default=None,
                    help="Run dir to scan for failed tasks; only the failed subset is copied.")
    return ap.parse_args()


def iter_source_tasks(source: Path) -> Iterable[Path]:
    """Yield per-task JSON files under either a flat or `<cat>/*.json` source."""
    if any(p.is_file() and p.suffix == ".json" and not p.name.startswith("_")
           for p in source.iterdir()):
        for src in sorted(source.glob("*.json")):
            if not src.name.startswith("_"):
                yield src
        return
    for cat_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        for src in sorted(cat_dir.glob("*.json")):
            if not src.name.startswith("_"):
                yield src


def category_of(src: Path, source_root: Path) -> str:
    try:
        rel = src.relative_to(source_root)
    except ValueError:
        return src.parent.name
    parts = rel.parts
    return parts[0] if len(parts) > 1 else source_root.name


def write_one_task(src: Path, dst_dir: Path, source_root: Path) -> dict:
    data = json.loads(src.read_text(encoding="utf-8"))
    metadata = data.get("metadata") or {}

    question_en = (metadata.get("question_en") or metadata.get("question") or "").strip()
    if not question_en:
        raise ValueError(f"Missing question_en/question in {src}")

    answer_en = (
        metadata.get("answer_en")
        or metadata.get("answer")
        or data.get("gold_answer")
        or ""
    )
    answer_en = str(answer_en).strip()
    if not answer_en:
        raise ValueError(f"Missing answer_en/answer/gold_answer in {src}")

    task = dict(data)
    task["gold_answer"] = answer_en
    task_input = dict(task.get("input") or {})
    task_input["prompt"] = build_prompt(question_en)
    task["input"] = task_input

    out_path = dst_dir / src.name
    write_json(out_path, task)
    return {
        "category": category_of(src, source_root),
        "file": src.name,
        "task_id": task.get("task_id") or src.stem,
    }


def build_tasks_from_jsonl(source: Path, task_dir: Path, force: bool) -> dict:
    """Build the flat task dir from the released `final.jsonl` (one task per row)."""
    manifest_path = task_dir / "_manifest.json"
    if manifest_path.is_file() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[prepare] Reusing existing task dir: {task_dir} (tasks={existing.get('task_count')})")
        return existing

    if task_dir.exists():
        shutil.rmtree(task_dir)
    ensure_dir(task_dir)

    selected: List[dict] = []
    categories: set[str] = set()
    with source.open(encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            task_id = str(row["task_id"])
            question = str(row.get("question") or "").strip()
            answer = str(row.get("answer") or "").strip()
            if not question or not answer:
                raise ValueError(f"Missing question/answer for {task_id} ({source}:{line_no})")
            image_list = list(row.get("image_list") or [])
            if not image_list:
                raise ValueError(f"Missing image_list for {task_id} ({source}:{line_no})")
            category = str(row.get("category") or "Unknown")
            task = {
                "task_id": task_id,
                "source": source.name,
                "source_line": line_no,
                "category": category,
                "gold_answer": answer,
                "input": {"prompt": build_prompt(question), "image_list": image_list},
                "metadata": {
                    "category": category,
                    "question": question,
                    "answer": answer,
                    "image_list": image_list,
                    "difficulty": row.get("difficulty"),
                    "dependency": row.get("dependency"),
                    "source_file": source.name,
                    "source_line": line_no,
                },
            }
            write_json(task_dir / f"{task_id}.json", task)
            selected.append({"category": category, "file": f"{task_id}.json", "task_id": task_id})
            categories.add(category)

    manifest = {
        "source_jsonl": str(source),
        "output_dir": str(task_dir),
        "task_count": len(selected),
        "category_count": len(categories),
        "categories": sorted(categories),
        "selected": selected,
    }
    write_json(manifest_path, manifest)
    print(f"[prepare] Built task dir: {task_dir} (tasks={len(selected)}, categories={len(categories)})")
    return manifest


def build_flat_tasks(source: Path, task_dir: Path, force: bool) -> dict:
    manifest_path = task_dir / "_manifest.json"
    if manifest_path.is_file() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[prepare] Reusing existing task dir: {task_dir} (tasks={existing.get('task_count')})")
        return existing

    if task_dir.exists():
        shutil.rmtree(task_dir)
    ensure_dir(task_dir)

    selected: List[dict] = []
    categories: set[str] = set()
    for src in iter_source_tasks(source):
        row = write_one_task(src, task_dir, source)
        selected.append(row)
        categories.add(row["category"])

    manifest = {
        "source_task_root": str(source),
        "output_dir": str(task_dir),
        "task_count": len(selected),
        "category_count": len(categories),
        "categories": sorted(categories),
        "selected": selected,
    }
    write_json(manifest_path, manifest)
    print(f"[prepare] Built task dir: {task_dir} (tasks={len(selected)}, categories={len(categories)})")
    return manifest


def detect_failed_task_ids(run_dir: Path, task_ids: Iterable[str]) -> List[str]:
    """A task is considered failed when its `model_answer.txt` is missing or empty."""
    failed: List[str] = []
    for tid in task_ids:
        sub = run_dir / tid
        ans = sub / "model_answer.txt"
        if not ans.is_file() or not ans.read_text(encoding="utf-8").strip():
            failed.append(tid)
    return failed


def build_retry_subset(source: Path, task_dir: Path, run_dir: Path, force: bool) -> dict:
    """Copy only the failed-task JSON files from `source` into `task_dir`.

    `source` may be either a flat task_dir (preferred, fast path) or the
    `local_tasks/<cat>` style root (auto-flattened in memory).
    """
    if not run_dir.is_dir():
        raise FileNotFoundError(f"--retry-from path is not a directory: {run_dir}")

    src_paths = {p.stem: p for p in iter_source_tasks(source)}
    if not src_paths:
        raise RuntimeError(f"No source tasks discovered under {source}")

    failed_ids = detect_failed_task_ids(run_dir, src_paths.keys())
    if not failed_ids:
        print(f"[prepare] No failed tasks under {run_dir}; nothing to retry.")
        if task_dir.exists() and not force:
            print(f"[prepare] Leaving {task_dir} untouched.")
        else:
            ensure_dir(task_dir)
            write_json(task_dir / "_manifest.json", {
                "source_task_root": str(source),
                "output_dir": str(task_dir),
                "task_count": 0,
                "selected": [],
                "retry_from": str(run_dir),
            })
        return {"task_count": 0, "failed_ids": []}

    if task_dir.exists():
        if not force:
            raise RuntimeError(
                f"--task-dir already exists: {task_dir}. Pass --force to overwrite."
            )
        shutil.rmtree(task_dir)
    ensure_dir(task_dir)

    selected: List[dict] = []
    for tid in failed_ids:
        src = src_paths[tid]
        row = write_one_task(src, task_dir, source)
        selected.append(row)

    manifest = {
        "source_task_root": str(source),
        "output_dir": str(task_dir),
        "task_count": len(selected),
        "retry_from": str(run_dir),
        "selected": selected,
    }
    write_json(task_dir / "_manifest.json", manifest)
    print(f"[prepare] Retry subset built: {task_dir} (failed={len(failed_ids)})")
    return manifest


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    task_dir = args.task_dir.expanduser().resolve()
    if source.is_file() and source.suffix == ".jsonl" and args.retry_from is None:
        build_tasks_from_jsonl(source, task_dir, args.force)
        return
    if not source.is_dir():
        raise FileNotFoundError(f"--source not found: {source}")

    if args.retry_from is not None:
        build_retry_subset(source, task_dir, args.retry_from.expanduser().resolve(), args.force)
    else:
        build_flat_tasks(source, task_dir, args.force)


if __name__ == "__main__":
    main()
