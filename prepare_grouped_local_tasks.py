#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from common_utils import ensure_dir, write_json
from prepare_local_tasks import build_prompt


DATASET_ALIASES: List[Tuple[str, Optional[str]]] = [
    ("multi-chart-qa-lyd-50", "multichartqa-lyd-new20.jsonl"),
    ("MME-Realworld-counting", "MME-Realworld-count.jsonl"),
    ("Serbian Road Traffic Dataset", "Road_Traffic_in_Serbia.jsonl"),
    ("VisualSphinx", "VisualSphinx-V1-Benchmark.jsonl"),
    ("VisualSphnix", "VisualSphinx-V1-Benchmark.jsonl"),
    ("Find-the-missing-part", "find_missing_part.jsonl"),
    ("Spot-the-difference", "Spot-the-difference.jsonl"),
    ("MMLongBench-Doc", "MMLongBench-Doc.jsonl"),
    ("word_eye_challange", "word_eye_challange.jsonl"),
    ("4K-Rain13k-1", "4kRain-13k-1.jsonl"),
    ("Color_Blindness", "color-blindness.jsonl"),
    ("MME-Realworld-color", "MME-Realworld-color.jsonl"),
    ("MME-Realworld-ocr", "MME-Realworld-ocr.jsonl"),
    ("multi-chart-qa", "multichart-qa.jsonl"),
    ("eye_challange", "eye_challange.jsonl"),
    ("AlgoPuzzles", "AlgoPuzzleVQA.jsonl"),
    ("VisualPuzzles", "VisualPuzzles.jsonl"),
    ("4K-Rain13k", "4KRain-13k.jsonl"),
    ("4KDehaze-1", "4KDehaze-1.jsonl"),
    ("HRbench-4K", "HRbench-4k.jsonl"),
    ("HRbench-8K", "HRbench-8k.jsonl"),
    ("OmniCount-1", "OmniCount-191-1.jsonl"),
    ("count-pairs", "count-pairs.jsonl"),
    ("DocPTBench", "docptbench.jsonl"),
    ("VisionMath", "VisionMath.jsonl"),
    ("Color_Blindness", "color-blindness.jsonl"),
    ("RSHR-Bench", "RSHR-Bench.jsonl"),
    ("Stack 2D", "Stacks-2D-Real.jsonl"),
    ("UHD-4K-1", "uhd4k-1.jsonl"),
    ("4KDehaze", "4KDehaze.jsonl"),
    ("OmniCount", "OmniCount-191.jsonl"),
    ("MAPLM-QA", "mappl_v1_5.jsonl"),
    ("HRVQA-1", "HRVQA-1.jsonl"),
    ("TickTock", "TickTockVQA.jsonl"),
    ("sentences", "OCR-sentences.jsonl"),
    ("UHD-4K", "udh4k.jsonl"),
    ("HRVQA", "HRVQA.jsonl"),
    ("GVIL", "GVIL.jsonl"),
    ("maze", "maze.jsonl"),
    ("MV-Math", None),
]


def normalize_label(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(dash, "-")
    return re.sub(r"\s+", " ", text).strip()


def slugify(text: str) -> str:
    text = normalize_label(text).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_") or "task"


def parse_int(text: str) -> Optional[int]:
    text = (text or "").strip()
    return int(text) if text else None


def source_for_dataset(dataset_name: str, source_files: Optional[Set[str]] = None) -> Tuple[Optional[str], str]:
    normalized = normalize_label(dataset_name)
    lowered = normalized.lower()
    if source_files:
        source_lookup = {normalize_label(source).lower(): source for source in source_files}
        direct = source_lookup.get(lowered)
        if direct:
            return direct, normalized

        with_suffix = f"{normalized}.jsonl"
        suffix_match = source_lookup.get(with_suffix.lower())
        if suffix_match:
            return suffix_match, normalized

    if lowered.endswith(".jsonl"):
        return normalized, normalized

    aliases = sorted(DATASET_ALIASES, key=lambda item: len(item[0]), reverse=True)

    for alias, source_file in aliases:
        if normalize_label(alias).lower() == lowered:
            return source_file, alias
    for alias, source_file in aliases:
        if normalize_label(alias).lower() in lowered:
            return source_file, alias

    raise KeyError(f"No source_file mapping for dataset label: {dataset_name}")


def read_index(index_csv: Path, source_files: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    category = ""
    with index_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row_no, row in enumerate(reader, start=2):
            if not any(cell.strip() for cell in row):
                continue

            first = normalize_label(row[0] if len(row) > 0 else "")
            dataset_name = normalize_label(row[1] if len(row) > 1 else "")
            expected_count = parse_int(row[2] if len(row) > 2 else "")

            if first:
                category = first
            if not dataset_name:
                continue
            if not category:
                raise ValueError(f"Missing category before row {row_no}")

            source_file, matched_alias = source_for_dataset(dataset_name, source_files)
            entries.append(
                {
                    "row_no": row_no,
                    "category": category,
                    "dataset_name": dataset_name,
                    "expected_count": expected_count,
                    "source_file": source_file,
                    "matched_alias": matched_alias,
                }
            )
    return entries


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["_all_jsonl_line"] = line_no
            rows.append(obj)
    return rows


def collect_source_files(rows: List[Dict[str, Any]]) -> Set[str]:
    source_files: Set[str] = set()
    for row in rows:
        source_file = row.get("source_file")
        if not source_file:
            raise ValueError(f"Missing source_file at all_0427 line {row.get('_all_jsonl_line')}")
        source_files.add(str(source_file))
    return source_files


def validate_images(rows: List[Dict[str, Any]], dataset_root: Path) -> List[str]:
    missing: List[str] = []
    for row in rows:
        image_list = row.get("image_list") or row.get("images")
        if not isinstance(image_list, list):
            missing.append(f"line {row.get('_all_jsonl_line')}: image_list is not a list")
            continue
        for rel in image_list:
            p = Path(str(rel))
            if not p.is_absolute():
                p = dataset_root / p
            if not p.exists():
                missing.append(f"line {row.get('_all_jsonl_line')}: {rel}")
                if len(missing) >= 20:
                    return missing
    return missing


def validate_index(entries: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> None:
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source_file = row.get("source_file")
        if not source_file:
            raise ValueError(f"Missing source_file at all_0427 line {row.get('_all_jsonl_line')}")
        by_source[str(source_file)].append(row)

    mapped_sources = [entry["source_file"] for entry in entries if entry["source_file"]]
    duplicate_sources = sorted(source for source in set(mapped_sources) if mapped_sources.count(source) > 1)
    if duplicate_sources:
        raise ValueError(f"Duplicate source_file mappings in index: {duplicate_sources}")

    errors: List[str] = []
    for entry in entries:
        source_file = entry["source_file"]
        expected_count = entry["expected_count"]
        if source_file is None:
            continue

        actual_count = len(by_source.get(source_file, []))
        if actual_count == 0:
            errors.append(f"{entry['dataset_name']} -> {source_file}: no records found")
        if expected_count is not None and actual_count != expected_count:
            errors.append(
                f"{entry['dataset_name']} -> {source_file}: expected {expected_count}, got {actual_count}"
            )

    unassigned = sorted(set(by_source) - set(mapped_sources))
    if unassigned:
        errors.append(f"Unassigned source_file values: {unassigned}")

    if errors:
        raise ValueError("Index validation failed:\n" + "\n".join(errors))


def build_task(
    record: Dict[str, Any],
    task_id: str,
    input_jsonl: Path,
    entry: Dict[str, Any],
) -> Dict[str, Any]:
    question = (record.get("question_en") or record.get("question") or "").strip()
    if not question:
        raise ValueError(f"Missing question at all_0427 line {record.get('_all_jsonl_line')}")

    image_list = record.get("image_list") or record.get("images")
    if not isinstance(image_list, list) or not image_list:
        raise ValueError(f"Missing image_list at all_0427 line {record.get('_all_jsonl_line')}")

    gold_answer = (record.get("answer_en") or record.get("answer") or "").strip()
    if not gold_answer:
        raise ValueError(f"Missing answer at all_0427 line {record.get('_all_jsonl_line')}")

    return {
        "task_id": task_id,
        "source": input_jsonl.name,
        "source_line": record.get("_all_jsonl_line"),
        "category": entry["category"],
        "dataset_name": entry["dataset_name"],
        "gold_answer": gold_answer,
        "input": {
            "prompt": build_prompt(question),
            "image_list": image_list,
        },
        "metadata": {
            "category": entry["category"],
            "dataset_name": entry["dataset_name"],
            "expected_count": entry["expected_count"],
            "question": record.get("question"),
            "question_en": record.get("question_en"),
            "answer": record.get("answer"),
            "answer_en": record.get("answer_en"),
            "image_list": image_list,
            "source_file": record.get("source_file"),
            "source_line": record.get("source_line"),
            "all_0427_line": record.get("_all_jsonl_line"),
        },
    }


def clean_output(output_dir: Path, categories: List[str]) -> None:
    for category in categories:
        category_dir = output_dir / category
        if category_dir.exists():
            shutil.rmtree(category_dir)
    manifest = output_dir / "_manifest.json"
    if manifest.exists():
        manifest.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_jsonl", required=True, help="Path to all_0427.jsonl")
    ap.add_argument("--index_csv", required=True, help="Path to index.csv")
    ap.add_argument("--output_dir", required=True, help="Agentic-MME local_tasks directory")
    ap.add_argument("--dataset_root", default="", help="Optional root used to validate image paths")
    ap.add_argument("--clean", action="store_true", help="Remove generated category directories first")
    args = ap.parse_args()

    input_jsonl = Path(args.input_jsonl).resolve()
    index_csv = Path(args.index_csv).resolve()
    output_dir = ensure_dir(Path(args.output_dir).resolve())

    rows = read_jsonl(input_jsonl)
    entries = read_index(index_csv, collect_source_files(rows))
    validate_index(entries, rows)

    if args.dataset_root:
        missing_images = validate_images(rows, Path(args.dataset_root).resolve())
        if missing_images:
            raise FileNotFoundError("Missing images:\n" + "\n".join(missing_images))

    categories = list(dict.fromkeys(entry["category"] for entry in entries))
    if args.clean:
        clean_output(output_dir, categories)

    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["source_file"])].append(row)

    category_counts = {category: 0 for category in categories}
    category_datasets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped_entries: List[Dict[str, Any]] = []
    written = 0

    for entry in entries:
        source_file = entry["source_file"]
        if source_file is None:
            skipped_entries.append(entry)
            continue

        category = entry["category"]
        category_dir = ensure_dir(output_dir / category)
        records = by_source[source_file]
        category_datasets[category].append(
            {
                "dataset_name": entry["dataset_name"],
                "source_file": source_file,
                "expected_count": entry["expected_count"],
                "task_count": len(records),
            }
        )

        for record in records:
            category_counts[category] += 1
            task_id = f"{slugify(category)}_{category_counts[category]:04d}"
            task = build_task(record, task_id, input_jsonl, entry)
            write_json(category_dir / f"{task_id}.json", task)
            written += 1

    for category in categories:
        category_dir = ensure_dir(output_dir / category)
        manifest = {
            "category": category,
            "input_jsonl": str(input_jsonl),
            "index_csv": str(index_csv),
            "task_count": category_counts[category],
            "datasets": category_datasets.get(category, []),
        }
        write_json(category_dir / "_manifest.json", manifest)

    manifest = {
        "input_jsonl": str(input_jsonl),
        "index_csv": str(index_csv),
        "output_dir": str(output_dir),
        "category_count": len(categories),
        "task_count": len(rows),
        "written": written,
        "categories": [
            {
                "category": category,
                "task_count": category_counts[category],
                "path": str(output_dir / category),
            }
            for category in categories
        ],
        "skipped_index_entries": skipped_entries,
    }
    write_json(output_dir / "_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
