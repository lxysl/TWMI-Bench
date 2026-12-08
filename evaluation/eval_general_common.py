"""Shared helpers for TWMI-Bench trajectory evaluators."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable


JUDGE_APIS = ("openai-chat", "openai-responses", "gemini-generate")
JUDGE_SCHEMA_VERSION = "twmi-eval-v1"
EXCLUDED_TOOLS = {"get_image_size", "tool_search"}

TOOL_SHORT_DESC = {
    "zoom_in": "Zooms into a specified rectangular region of the image with a scale factor",
    "crop": "Crops a rectangular region from the image",
    "resize": "Resizes the image to specified dimensions or scale",
    "rotate": "Rotates the image by a specified angle",
    "autocontrast": "Applies automatic contrast enhancement",
    "sharpen": "Sharpens the image to enhance edges",
    "blur": "Applies Gaussian blur to reduce noise",
    "denoise": "Applies non-local means denoising",
    "canny": "Detects edges using the Canny algorithm",
    "threshold": "Applies binary/adaptive thresholding",
    "contours": "Finds and draws contours in the image",
    "connected_components_with_stats": "Labels connected components with area/centroid stats",
    "colorspace_gray": "Converts to grayscale",
    "colorspace_hsv": "Converts to HSV color space",
    "colorspace_lab": "Converts to LAB color space",
    "inrange_color": "Filters pixels within a color range",
    "histogram": "Computes and visualizes a color histogram",
    "morphology": "Applies morphological operations",
    "flip": "Flips the image horizontally or vertically",
    "translate": "Translates the image",
    "draw_grid": "Draws a grid overlay on the image",
    "draw_line": "Draws a line between two points",
    "draw_circle": "Draws a circle at a specified location",
    "hough_lines": "Detects straight lines using a Hough transform",
    "hough_circles": "Detects circles using a Hough transform",
    "features": "Detects image keypoints or features",
    "gradients": "Computes image gradients",
    "invert": "Inverts image colors",
    "convertscaleabs": "Adjusts brightness and contrast",
    "pyramid": "Creates an image pyramid",
    "multi_concat": "Concatenates multiple images",
    "multi_absdiff": "Computes absolute difference between images",
    "multi_addweighted": "Blends two images",
    "multi_template_match": "Finds a template image within another image",
    "multi_bitwise": "Performs bitwise operations between images",
    "multi_reduce": "Reduces multiple images by mean, max, or min",
    "multi_optical_flow": "Computes optical flow between images",
    "multi_feature_describe": "Extracts and matches features between images",
    "multi_descriptor_match": "Matches image descriptors",
    "multi_find_homography": "Finds a homography between images",
    "multi_estimate_affine": "Estimates an affine transform between images",
    "multi_ecc_align": "Aligns images using ECC",
    "multi_phase_correlate": "Computes phase correlation between images",
    "multi_seamless_clone": "Seamlessly clones a region between images",
    "multi_stereo_disparity": "Computes a stereo disparity map",
    "multi_stitcher": "Stitches multiple images into a panorama",
    "multi_background_subtraction": "Subtracts the background between frames",
    "multi_copyto": "Copies a masked region between images",
    "multi_arithmetic": "Performs arithmetic operations between images",
    "multi_blendlinear": "Blends images linearly with a mask",
    "template_match": "Finds a template within one image",
    "watershed": "Applies watershed segmentation",
    "grabcut": "Applies GrabCut foreground segmentation",
    "floodfill": "Applies flood fill from a seed point",
    "distance_transform": "Computes a distance transform",
    "dft": "Computes a discrete Fourier transform",
    "inpaint": "Fills masked image regions",
    "peak_local_max": "Finds local maxima in an image",
    "approx_poly": "Approximates a contour as a polygon",
    "arc_length": "Computes contour arc length",
    "contour_area": "Computes contour area",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def task_id_from_row(row: dict[str, Any]) -> str:
    record = row.get("record")
    candidates = (
        row.get("task_id"),
        row.get("sample_id"),
        record.get("task_id") if isinstance(record, dict) else None,
    )
    for value in candidates:
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def select_predictions(
    rows: list[dict[str, Any]],
    *,
    task_id: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if limit is not None and limit <= 0:
        return []
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in sorted(rows, key=task_id_from_row):
        resolved_id = task_id_from_row(row)
        if not resolved_id:
            raise ValueError("Prediction row has no non-empty task_id or sample_id")
        if resolved_id in seen:
            raise ValueError(f"Duplicate task ID in predictions: {resolved_id}")
        seen.add(resolved_id)
        if task_id and resolved_id != task_id:
            continue
        normalized = dict(row)
        normalized["task_id"] = resolved_id
        selected.append(normalized)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def prediction_path(
    predictions_dir: Path,
    model: str,
    protocol: str,
    explicit_name: str | None,
) -> Path:
    return predictions_dir / (explicit_name or f"{model}_{protocol}_predictions.jsonl")


def normalize_protocol(protocol: str) -> str:
    return "tool_search" if protocol == "tool-search" else protocol


def load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_task_info(task_file: str | os.PathLike[str] | None) -> tuple[str, int | None]:
    if not task_file:
        return "Unknown", None
    path = Path(task_file)
    if not path.is_file():
        return "Unknown", None
    task = load_json(path)
    if not isinstance(task, dict):
        return "Unknown", None
    source_line = task.get("source_line")
    if not isinstance(source_line, int):
        record = task.get("record")
        source_line = record.get("source_line") if isinstance(record, dict) else None
    return str(task.get("category") or "Unknown"), source_line if isinstance(source_line, int) else None


def task_source_from_prediction(row: dict[str, Any]) -> tuple[str, int | None]:
    task = load_json(Path(str(row.get("task_file")))) if row.get("task_file") else None
    if not isinstance(task, dict):
        task = {}
    record = task.get("record") if isinstance(task.get("record"), dict) else {}
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    source_file = task.get("source_file") or metadata.get("source_file") or record.get("source_file")
    source_line = metadata.get("source_line")
    if not isinstance(source_line, int):
        source_line = task.get("source_line")
    if not isinstance(source_line, int):
        source_line = record.get("source_line")
    if not source_file:
        prediction_record = row.get("record") if isinstance(row.get("record"), dict) else {}
        prediction_metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        source_file = (
            row.get("source_file")
            or prediction_metadata.get("source_file")
            or prediction_record.get("source_file")
        )
        if not isinstance(source_line, int):
            source_line = prediction_metadata.get("source_line")
    return str(source_file or ""), source_line if isinstance(source_line, int) else None


def category_from_prediction(row: dict[str, Any]) -> str:
    category, _ = load_task_info(row.get("task_file"))
    if category != "Unknown":
        return category
    record = row.get("record")
    if isinstance(record, dict):
        metadata = record.get("metadata")
        return str(record.get("category") or (metadata.get("category") if isinstance(metadata, dict) else None) or "Unknown")
    return str(row.get("category") or "Unknown")


def _reference_payload(row: dict[str, Any]) -> dict[str, Any] | None:
    reference = row.get("reference_trace")
    if isinstance(reference, dict):
        return reference
    if isinstance(row.get("traces"), list):
        return {"traces": row["traces"], "note": row.get("note", "")}
    if isinstance(row.get("trace"), list) or isinstance(row.get("steps"), list):
        return row
    return None


def _reference_steps(reference: dict[str, Any]) -> list[list[dict[str, Any]]]:
    if isinstance(reference.get("trace"), list):
        return [[step for step in reference["trace"] if isinstance(step, dict)]]
    if isinstance(reference.get("steps"), list):
        return [[step for step in reference["steps"] if isinstance(step, dict)]]
    traces = reference.get("traces")
    if not isinstance(traces, list):
        return []
    alternatives: list[list[dict[str, Any]]] = []
    for trace in traces:
        if not isinstance(trace, dict):
            continue
        steps = trace.get("steps", trace.get("trace", []))
        if isinstance(steps, list):
            alternatives.append([step for step in steps if isinstance(step, dict)])
    return alternatives


def has_reference_steps(reference: dict[str, Any] | None) -> bool:
    return bool(reference and any(_reference_steps(reference)))


def load_reference_traces(path: Path) -> dict[str, dict[Any, dict[str, Any]]]:
    by_task: dict[str, dict[str, Any]] = {}
    by_jsonl_line: dict[int, dict[str, Any]] = {}
    by_source: dict[tuple[str, int], dict[str, Any]] = {}
    for line_no, row in enumerate(read_jsonl(path), start=1):
        reference = _reference_payload(row)
        if not has_reference_steps(reference):
            continue
        task_id = task_id_from_row(row)
        if task_id:
            if task_id in by_task:
                raise ValueError(f"Duplicate task ID in reference trace: {task_id}")
            by_task[task_id] = reference
        by_jsonl_line[line_no] = reference
        source_file = row.get("source_file")
        source_line = row.get("source_line")
        if source_file and isinstance(source_line, int):
            source_name = str(source_file)
            by_source[(source_name, source_line)] = reference
            by_source[(Path(source_name).name, source_line)] = reference
    return {"by_task": by_task, "by_jsonl_line": by_jsonl_line, "by_source": by_source}


def reference_for_prediction(
    prediction: dict[str, Any],
    references: dict[str, dict[Any, dict[str, Any]]],
) -> dict[str, Any] | None:
    task_id = task_id_from_row(prediction)
    by_task = references["by_task"]
    if task_id in by_task:
        return by_task[task_id]
    source_file, source_line = task_source_from_prediction(prediction)
    if source_file and source_line is not None:
        reference = references["by_source"].get((source_file, source_line))
        if reference is None:
            reference = references["by_source"].get((Path(source_file).name, source_line))
        return reference
    if source_file:
        return None
    return references["by_jsonl_line"].get(source_line) if source_line is not None else None


def format_reference_trace(reference: dict[str, Any] | None) -> str:
    if not reference:
        return "(No reference trace available)"
    alternatives = _reference_steps(reference)
    blocks: list[str] = []
    for trace_index, steps in enumerate(alternatives, start=1):
        lines: list[str] = []
        visible_step = 0
        for step in steps:
            operation = step.get("operation", step.get("tool", step.get("tool_call", "?")))
            if operation == "get_image_size":
                continue
            visible_step += 1
            intent = step.get("intent", step.get("reason", step.get("rationale", "")))
            lines.append(f"Step {visible_step}: [{operation}] — {intent}")
        if not lines:
            continue
        if len(alternatives) > 1:
            lines.insert(0, f"Reference alternative {trace_index}:")
        blocks.append("\n".join(lines))
    note = str(reference.get("note") or "").replace("get_image_size", "").strip()
    if note:
        blocks.append(f"Note: {note}")
    return "\n\n".join(blocks) if blocks else "(No reference trace available)"


def format_tool_list() -> str:
    return "\n".join(f"- {name}: {description}" for name, description in sorted(TOOL_SHORT_DESC.items()))


def load_tool_use_list(run_dir: Path) -> list[dict[str, Any]] | None:
    rows = load_json(run_dir / "tool_use_list.json")
    if not isinstance(rows, list):
        return None
    return [row for row in rows if isinstance(row, dict)]


def format_model_trace(tool_use_list: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    visible_step = 0
    for entry in tool_use_list:
        tool = str(entry.get("tool_name") or "?")
        if tool in EXCLUDED_TOOLS:
            continue
        visible_step += 1
        args = entry.get("arguments") if isinstance(entry.get("arguments"), dict) else {}
        output = entry.get("output") if isinstance(entry.get("output"), dict) else {}
        label = args.get("label", "")
        params = {key: value for key, value in args.items() if key != "label"}
        ok = output.get("ok") is True or str(output.get("ok")).lower() == "true"
        if ok:
            output_description = "OK"
            if output.get("new_image_index") is not None:
                output_description = f"New Image {output['new_image_index']}"
            if output.get("size"):
                output_description += f"; size={output['size']}"
            if output.get("message"):
                output_description += f"; {output['message']}"
        else:
            output_description = f"FAILED: {output.get('error', 'unknown')}"
        label_text = f' -- "{label}"' if label else ""
        lines.append(
            f"Step {visible_step}: [{tool}] {json.dumps(params, ensure_ascii=False)}{label_text}\n"
            f"  -> {output_description}"
        )
    return "\n".join(lines) if lines else "(No meaningful tool calls made)"


_GEN_TURN_RE = re.compile(r"generated in turn\s+(\d+)", re.IGNORECASE)
_CODE_FILE_RE = re.compile(r"model_code_turn_(\d+)\.py$")
_CODE_BLOCK_PATTERNS = (
    re.compile(r"<code>(.*?)</code>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<python>(.*?)</python>", re.DOTALL | re.IGNORECASE),
    re.compile(r"```python(.*?)```", re.DOTALL | re.IGNORECASE),
    re.compile(r"```(.*?)```", re.DOTALL),
)
_HEADER_END_PREFIXES = ('print(f"Setup error:', "print(f'Setup error:")


def is_original(entry: dict[str, Any]) -> bool:
    label = str(entry.get("label") or "").lower()
    basename = Path(str(entry.get("path") or "")).name.lower()
    return label.startswith("original input image") or basename.startswith(("orig.", "orig_", "image_"))


def gen_turn_of(entry: dict[str, Any]) -> int | None:
    match = _GEN_TURN_RE.search(str(entry.get("label") or ""))
    return int(match.group(1)) if match else None


def resolve_entry_path(run_dir: Path, entry: dict[str, Any]) -> Path | None:
    stored = Path(str(entry.get("path") or ""))
    basename = stored.name
    if not basename:
        return None
    if is_original(entry):
        candidates = [run_dir / basename, stored]
    elif gen_turn_of(entry) is not None:
        candidates = [run_dir / "tool_images" / basename, stored]
    else:
        candidates = [run_dir / basename, run_dir / "tool_images" / basename, stored]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_image_index(run_dir: Path) -> list[dict[str, Any]] | None:
    rows = load_json(run_dir / "image_index.json")
    if not isinstance(rows, list):
        return None
    return [row for row in rows if isinstance(row, dict)]


def resolve_image_index(run_dir: Path, image_index: list[dict[str, Any]]) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for position, entry in enumerate(image_index):
        path = resolve_entry_path(run_dir, entry)
        if path is not None:
            resolved.append(
                {
                    "index": entry.get("index"),
                    "label": entry.get("label", ""),
                    "path": str(path),
                    "entry": entry,
                    "pos": position,
                }
            )
    return resolved


def original_images(run_dir: Path, image_index: list[dict[str, Any]]) -> list[str]:
    return [item["path"] for item in resolve_image_index(run_dir, image_index) if is_original(item["entry"])]


def image_map(run_dir: Path, image_index: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    return {item["index"]: item for item in resolve_image_index(run_dir, image_index)}


def collect_input_image_indices(arguments: dict[str, Any]) -> list[int]:
    indices: list[int] = []
    for key, value in arguments.items():
        if "image" not in key:
            continue
        if key.endswith("_index") and isinstance(value, int):
            indices.append(value)
        elif key.endswith("_indices") and isinstance(value, list):
            indices.extend(item for item in value if isinstance(item, int))
    return indices


def correctness_images(
    run_dir: Path,
    index_map: dict[Any, dict[str, Any]],
    entry: dict[str, Any],
) -> list[str]:
    arguments = entry.get("arguments") if isinstance(entry.get("arguments"), dict) else {}
    output = entry.get("output") if isinstance(entry.get("output"), dict) else {}
    paths: list[str] = []
    for image_index in collect_input_image_indices(arguments):
        item = index_map.get(image_index)
        if item:
            paths.append(item["path"])
    output_paths = output.get("output_paths") if isinstance(output.get("output_paths"), list) else []
    if output.get("output_path"):
        output_paths = [output["output_path"], *output_paths]
    for stored_path in output_paths:
        basename = Path(str(stored_path)).name
        for candidate in (run_dir / "tool_images" / basename, run_dir / basename, Path(str(stored_path))):
            if candidate.is_file():
                paths.append(str(candidate.resolve()))
                break
    new_image_index = output.get("new_image_index")
    if new_image_index in index_map:
        paths.append(index_map[new_image_index]["path"])
    return list(dict.fromkeys(paths))


def list_code_turns(run_dir: Path) -> list[tuple[int, str]]:
    turns: list[tuple[int, str]] = []
    if not run_dir.is_dir():
        return turns
    for path in run_dir.iterdir():
        match = _CODE_FILE_RE.fullmatch(path.name)
        if match:
            turns.append((int(match.group(1)), path.read_text(encoding="utf-8", errors="replace")))
    return sorted(turns)


def load_turn_code(run_dir: Path, turn: int) -> str | None:
    path = run_dir / f"model_code_turn_{turn}.py"
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None


def _extract_code_block(raw_output: str) -> str | None:
    for pattern in _CODE_BLOCK_PATTERNS:
        match = pattern.search(raw_output)
        if match:
            code = match.group(1).strip()
            code = re.sub(r"^```python\s*\n?", "", code, flags=re.I)
            code = re.sub(r"^```\s*\n?", "", code)
            code = re.sub(r"\n?```\s*$", "", code)
            return code.strip()
    return None


def load_raw_model_code(run_dir: Path, turn: int) -> str | None:
    """Return the complete code block emitted by the model for one executed turn."""
    raw_path = run_dir / f"raw_model_output_turn_{turn}.txt"
    if not raw_path.is_file():
        return None
    return _extract_code_block(raw_path.read_text(encoding="utf-8", errors="replace"))


def _model_start_line(wrapped_code: str, raw_code: str) -> int:
    target = [line.strip() for line in raw_code.splitlines() if line.strip()][:4]
    wrapped_nonempty = [
        (line_no, line.strip())
        for line_no, line in enumerate(wrapped_code.splitlines(), start=1)
        if line.strip()
    ]
    if target:
        for start in range(len(wrapped_nonempty) - len(target) + 1):
            if [wrapped_nonempty[start + offset][1] for offset in range(len(target))] == target:
                return wrapped_nonempty[start][0]
    for line_no, line in enumerate(wrapped_code.splitlines(), start=1):
        stripped = line.strip()
        if any(stripped.startswith(prefix) for prefix in _HEADER_END_PREFIXES):
            return line_no + 1
    return 1


def render_turn_code(run_dir: Path, turn: int, wrapped_code: str) -> str | None:
    raw_code = load_raw_model_code(run_dir, turn)
    if raw_code is None:
        return None
    start_line = _model_start_line(wrapped_code, raw_code)
    return "\n".join(
        f"{line_no:>4}| {line}"
        for line_no, line in enumerate(raw_code.strip("\n").splitlines(), start=start_line)
    )


def load_ophist_by_turn(run_dir: Path) -> dict[int, dict[str, int]]:
    payload = load_json(run_dir / "ast_ops_parse.json")
    if not isinstance(payload, dict):
        return {}
    result: dict[int, dict[str, int]] = {}
    for turn in payload.get("turns", []):
        if isinstance(turn, dict) and isinstance(turn.get("turn"), int):
            result[turn["turn"]] = dict(turn.get("op_hist") or {})
    return result


def sample_evenly(items: list[Any], maximum: int) -> tuple[list[Any], bool]:
    if maximum <= 0 or len(items) <= maximum:
        return items, False
    if maximum == 1:
        return [items[-1]], True
    indices = sorted({round(index * (len(items) - 1) / (maximum - 1)) for index in range(maximum)})
    return [items[index] for index in indices], True


def col_label(index: int) -> str:
    label = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        label = chr(ord("A") + remainder) + label
    return label


def endpoint_for_transport(api: str, model: str, base_url: str) -> str | None:
    if not base_url.strip():
        return None
    endpoint = base_url.rstrip("/")
    if api == "openai-chat":
        return endpoint if endpoint.endswith("/chat/completions") else endpoint + "/chat/completions"
    if api == "openai-responses":
        return endpoint if endpoint.endswith("/responses") else endpoint + "/responses"
    if endpoint.endswith(":generateContent"):
        return endpoint
    if endpoint.endswith("/models"):
        return f"{endpoint}/{model}:generateContent"
    if endpoint.endswith(("/v1", "/v1beta")):
        return f"{endpoint}/models/{model}:generateContent"
    return f"{endpoint}/v1beta/models/{model}:generateContent"


def run_judge(
    *,
    input_path: Path,
    output_path: Path,
    python_bin: str,
    tool: Path,
    judge_api: str,
    judge_model: str,
    judge_ak_file: Path,
    base_url: str,
    max_tokens: int,
    concurrency: int,
    image_detail: str | None = None,
    temperature: float | None = None,
) -> None:
    cmd = [
        python_bin,
        str(tool),
        "--input-jsonl",
        str(input_path),
        "--output-jsonl",
        str(output_path),
        "--prompt",
        "{{prompt_text}}",
        "--id-field",
        "sample_id",
        "--api",
        judge_api,
        "--model",
        judge_model,
        "--ak-file",
        str(judge_ak_file),
        "--max-tokens",
        str(max_tokens),
        "--concurrency",
        str(concurrency),
    ]
    endpoint = endpoint_for_transport(judge_api, judge_model, base_url)
    if endpoint:
        cmd.extend(("--endpoint", endpoint))
    if image_detail:
        cmd.extend(("--image-detail", image_detail))
    if temperature is not None:
        cmd.extend(("--temperature", str(temperature)))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Judge failed with exit code {result.returncode}")


def output_record(output: dict[str, Any]) -> dict[str, Any]:
    record = output.get("record")
    return record if isinstance(record, dict) else {}


def index_judge_outputs(path: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return indexed
    for output in read_jsonl(path):
        record = output_record(output)
        sample_id = str(output.get("sample_id") or record.get("sample_id") or "").strip()
        if sample_id:
            indexed[sample_id] = output
    return indexed


def tagged_reason(response_text: str) -> str:
    match = re.search(r"<(?:reasoning|reason)>\s*(.*?)\s*</(?:reasoning|reason)>", response_text, re.I | re.S)
    return match.group(1).strip() if match else response_text.strip()[:500]


def safe_ratio(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def metric_text(value: float | None, digits: int = 4) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"
