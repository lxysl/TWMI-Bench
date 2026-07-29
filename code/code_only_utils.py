#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Code-only helpers for local general runners.

This module intentionally has no dependency on search tools or the OpenAI
general runner. Local Thyme/DeepEyes rollouts use it to parse XML-style model
outputs and execute Python image-processing code.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))
from typing import Any, Dict, List, Tuple

_CODE_RE = re.compile(r"<code>(.*?)</code>", re.IGNORECASE | re.DOTALL)
_PYTHON_TAG_RE = re.compile(r"<python>(.*?)</python>", re.IGNORECASE | re.DOTALL)
_FENCED_CODE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_ANSWER_UNCLOSED_RE = re.compile(r"<answer>(.*)", re.IGNORECASE | re.DOTALL)
_TOOL_LOG_RE = re.compile(r"<tool_log>(.*?)</tool_log>", re.IGNORECASE | re.DOTALL)
_THINKING_RE = re.compile(r"<think(?:ing)?>(.*?)</think(?:ing)?>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_TAG_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_TAG_RE = re.compile(r"</think>", re.IGNORECASE)


def normalize_model_output_text(text: str) -> Tuple[str, List[str], Dict[str, Any]]:
    """Normalize malformed XML-ish model output before parsing.

    Current fixes:
    - Auto-close unmatched <think> tags so the same assistant turn can be
      preserved in conversation state and the rollout can continue.
    """
    normalized = text or ""
    warnings: List[str] = []
    flags: Dict[str, Any] = {}

    open_tags = list(_THINK_OPEN_TAG_RE.finditer(normalized))
    close_tags = list(_THINK_CLOSE_TAG_RE.finditer(normalized))
    if len(open_tags) > len(close_tags):
        missing = len(open_tags) - len(close_tags)
        closes: List[str] = []
        unmatched_opens = open_tags[len(close_tags):]
        for m in reversed(unmatched_opens):
            closes.append("</think>")
        normalized = normalized + "".join(closes)
        flags["had_unclosed_think"] = True
        warnings.append(
            f"Found unclosed <think> tag, auto-closed {missing} tag(s) and will continue the same session"
        )

    return normalized, warnings, flags


def parse_model_output(text: str) -> Tuple[str, str, str, List[Dict[str, Any]], List[str]]:
    """Return (thinking, python_code, final_answer, unsupported_tool_log, warnings)."""
    warnings: List[str] = []

    thinking_m = _THINKING_RE.search(text or "")
    code_m = _CODE_RE.search(text or "")
    if not code_m:
        code_m = _PYTHON_TAG_RE.search(text or "")
    if not code_m:
        code_m = _FENCED_CODE_RE.search(text or "")
    ans_m = _ANSWER_RE.search(text or "")
    log_m = _TOOL_LOG_RE.search(text or "")

    thinking = (thinking_m.group(1) if thinking_m else "").strip()
    code = (code_m.group(1) if code_m else "").strip()

    if code:
        code = re.sub(r"^```python\s*\n?", "", code)
        code = re.sub(r"^```\s*\n?", "", code)
        code = re.sub(r"\n?```\s*$", "", code)
        code = code.strip()

    ans = ""
    if ans_m:
        ans = ans_m.group(1).strip()
    else:
        unclosed_m = _ANSWER_UNCLOSED_RE.search(text or "")
        if unclosed_m:
            ans = unclosed_m.group(1).strip()
            warnings.append("Found unclosed <answer> tag, extracted content anyway")
        elif not code_m and not log_m and not thinking_m:
            clean_text = (text or "").strip()
            if clean_text:
                ans = clean_text
                warnings.append("No <answer> tag found, using entire response as answer")

    tool_log: List[Dict[str, Any]] = []
    if log_m:
        raw = (log_m.group(1) or "").strip()
        if raw:
            try:
                obj = json.loads(raw)
                if isinstance(obj, list):
                    if len(obj) == 1 and isinstance(obj[0], list):
                        obj = obj[0]
                    tool_log = [x for x in obj if isinstance(x, dict)]
                    if len(tool_log) != len(obj):
                        warnings.append(
                            f"Some tool_log items ({len(obj) - len(tool_log)}) were not JSON objects and were ignored."
                        )
                else:
                    warnings.append("tool_log must be a JSON array; got non-array. Ignored.")
            except Exception as e:
                warnings.append(f"Failed to parse tool_log JSON: {e}")

    return thinking, code, ans, tool_log, warnings


def list_transformed_images(tool_images_dir: Path) -> List[Path]:
    """List transformed_image_*.png files in numeric order."""
    if not tool_images_dir.exists():
        return []
    imgs = [
        p
        for p in tool_images_dir.iterdir()
        if p.is_file() and re.match(r"^transformed_image_\d+\.png$", p.name, re.I)
    ]

    def key(p: Path) -> int:
        m = re.search(r"(\d+)", p.stem)
        return int(m.group(1)) if m else 0

    return sorted(imgs, key=key)


def list_all_output_images(tool_images_dir: Path) -> List[Path]:
    """List all image files in tool_images_dir, sorted by modification time."""
    if not tool_images_dir.exists():
        return []
    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff", ".tif"}
    imgs = [p for p in tool_images_dir.iterdir() if p.is_file() and p.suffix.lower() in img_exts]
    return sorted(imgs, key=lambda p: p.stat().st_mtime)


def exec_python_file(
    python_exe: str,
    script_path: Path,
    cwd: Path,
    env: Dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    """Execute a Python file in a subprocess and capture stdout/stderr."""
    p = subprocess.run(
        [python_exe, script_path.name],
        cwd=str(cwd),
        env={**os.environ, **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
        text=True,
    )
    stdout_path.write_text(p.stdout or "", encoding="utf-8")
    stderr_path.write_text(p.stderr or "", encoding="utf-8")
    return {
        "ok": "true" if p.returncode == 0 else "false",
        "returncode": p.returncode,
        "stdout": p.stdout or "",
        "stderr": p.stderr or "",
        "script_path": str(script_path),
    }


def write_replay_script(run_dir: Path) -> None:
    """Create a replay script that re-executes the model's saved code.

    Compatible with the 1-based on-disk naming (image_1.png .. image_N.png)
    introduced in the image_index migration. Detects N at replay time by
    scanning the run directory, so the script works for both single-image
    and multi-image runs without needing to know N at write time.
    """
    script = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import os
import re
import runpy
from pathlib import Path
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))

RUN_DIR = Path(__file__).resolve().parent
CODE = RUN_DIR / 'model_code.py'
OUT = RUN_DIR / 'tool_images'
OUT.mkdir(parents=True, exist_ok=True)

# 1-based original image filenames: image_1.png .. image_N.png
_image_re = re.compile(r'^image_(\\d+)\\.png$', re.IGNORECASE)
_orig_paths = sorted(
    (p for p in RUN_DIR.iterdir() if _image_re.match(p.name)),
    key=lambda p: int(_image_re.match(p.name).group(1)),
)

# Legacy fallback for old runs that saved a single image as orig.png
if not _orig_paths:
    legacy = RUN_DIR / 'orig.png'
    if legacy.exists():
        _orig_paths = [legacy]

if not _orig_paths:
    raise FileNotFoundError(
        f"No image_*.png or orig.png found in {RUN_DIR}; cannot replay."
    )

os.environ['ORIGINAL_IMAGE_PATH'] = str(_orig_paths[0])
os.environ['ORIGINAL_IMAGE_PATHS'] = json.dumps([str(p) for p in _orig_paths])
os.environ['ORIGINAL_IMAGE_COUNT'] = str(len(_orig_paths))
os.environ['LOCAL_INPUT_IMAGE_PATH'] = str(_orig_paths[0])  # legacy alias
os.environ['PROCESSED_IMAGE_SAVE_PATH'] = str(OUT)
os.environ['NEXT_IMAGE_INDEX'] = str(len(_orig_paths) + 1)

runpy.run_path(str(CODE), run_name='__main__')
print('Done. Outputs in:', OUT)
'''
    (run_dir / "replay_general.py").write_text(script, encoding="utf-8")
