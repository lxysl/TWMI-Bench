#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from common_utils import ensure_dir, write_json


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["_jsonl_line"] = line_no
            rows.append(obj)
    return rows


def build_prompt(question: str) -> str:
    mcq_hint = ""
    if any(token in question for token in ("A.", "B.", "C.", "D.", "A、", "B、", "C、", "D、")):
        mcq_hint = "\nIf this is multiple choice, output only the option letter."
    else:
        mcq_hint = "\nOutput only a short final answer."
    return (
        "Solve this visual question using the provided image tools whenever needed.\n"
        "Inspect the image carefully before answering."
        f"{mcq_hint}\n\n"
        f"Question:\n{question}"
    )


def convert_record(record: Dict[str, Any], idx: int, source_name: str) -> Dict[str, Any]:
    question = (record.get("question_en") or record.get("question") or "").strip()
    if not question:
        raise ValueError(f"Missing question text at record {idx}")

    image_list = record.get("image_list") or record.get("images")
    if not image_list:
        raise ValueError(f"Missing image_list at record {idx}")
    if not isinstance(image_list, list):
        raise TypeError(f"image_list must be a list at record {idx}")

    gold_answer = (record.get("answer_en") or record.get("answer") or "").strip()
    if not gold_answer:
        raise ValueError(f"Missing answer at record {idx}")

    task_id = f"mme_realworld_en_{idx:04d}"
    return {
        "task_id": task_id,
        "source": source_name,
        "source_line": record.get("source_line") or record.get("_jsonl_line"),
        "gold_answer": gold_answer,
        "input": {
            "prompt": build_prompt(question),
            "image_list": image_list,
        },
        "metadata": {
            "question": record.get("question"),
            "question_en": record.get("question_en"),
            "answer": record.get("answer"),
            "answer_en": record.get("answer_en"),
            "image_list": image_list,
            "source_file": record.get("source_file"),
            "source_line": record.get("source_line"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_jsonl", required=True, help="Path to source JSONL dataset")
    ap.add_argument("--output_dir", required=True, help="Directory to write one-task-per-json files")
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing task JSON files",
    )
    args = ap.parse_args()

    input_jsonl = Path(args.input_jsonl).resolve()
    output_dir = ensure_dir(Path(args.output_dir).resolve())

    rows = read_jsonl(input_jsonl)
    written = 0
    skipped = 0
    for idx, row in enumerate(rows, start=1):
        task = convert_record(row, idx, input_jsonl.name)
        out_path = output_dir / f"{task['task_id']}.json"
        if out_path.exists() and not args.force:
            skipped += 1
            continue
        write_json(out_path, task)
        written += 1

    manifest = {
        "input_jsonl": str(input_jsonl),
        "task_count": len(rows),
        "written": written,
        "skipped": skipped,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
