"""Shared helpers for general-protocol trajectory evaluation.

Used by eval_intent_general.py and eval_correctness_general.py.
See my-doc/code_ast/general_trace_eval_plan.md.
"""

import json
import os
import re

_GEN_TURN_RE = re.compile(r"generated in turn\s+(\d+)", re.IGNORECASE)
_CODE_FILE_RE = re.compile(r"model_code_turn_(\d+)\.py$")
# raw_model_output code fences, tried in order.
_CODE_BLOCK_PATS = (
    re.compile(r"<code>(.*?)</code>", re.DOTALL | re.IGNORECASE),
    re.compile(r"```python(.*?)```", re.DOTALL | re.IGNORECASE),
    re.compile(r"```(.*?)```", re.DOTALL),
)


# ─── generic IO ──────────────────────────────────────────────────────────────


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_predictions(eval_results_base, run_model):
    pred_path = os.path.join(eval_results_base, "general",
                             f"{run_model}_general_predictions.jsonl")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"predictions file not found: {pred_path}")
    preds = []
    with open(pred_path) as f:
        for line in f:
            line = line.strip()
            if line:
                preds.append(json.loads(line))
    return preds


def load_task_info(task_file):
    with open(task_file) as f:
        task = json.load(f)
    return task.get("category", "Unknown"), task.get("source_line")


# ─── image_index.json: label classification + path re-resolution (plan §1.1) ──


def is_original(entry):
    return str(entry.get("label", "")).lower().startswith("original input image")


def gen_turn_of(entry):
    m = _GEN_TURN_RE.search(str(entry.get("label", "")))
    return int(m.group(1)) if m else None


def resolve_entry_path(run_dir, entry):
    """Re-resolve an image_index.json entry against run_dir; never trust the
    stored absolute path (stale /data/oss_bucket_0/... for thyme/deepeyes).
    Returns a real path or None."""
    base = os.path.basename(str(entry.get("path", "")))
    if not base:
        return None
    if is_original(entry):
        candidates = [os.path.join(run_dir, base)]
    elif gen_turn_of(entry) is not None:
        candidates = [os.path.join(run_dir, "tool_images", base)]
    else:
        candidates = [os.path.join(run_dir, base),
                      os.path.join(run_dir, "tool_images", base)]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def load_image_index(run_dir):
    return load_json(os.path.join(run_dir, "image_index.json"))


def resolve_image_index(run_dir, image_index):
    """Return [{index,label,path,entry,pos}] for entries that exist on disk,
    IN GENERATION ORDER (image_index.json list order == mtime order, see
    run_general_script_*.py `new_imgs.sort(key=... st_mtime)`). `pos` is the
    0-based position in the ORIGINAL list; numeric `index` is NOT the generation
    order (loops can produce e.g. 4,7,5,8,6,9). Do NOT sort by index."""
    out = []
    if not image_index:
        return out
    for pos, e in enumerate(image_index):
        p = resolve_entry_path(run_dir, e)
        if p:
            out.append({"index": e.get("index"), "label": e.get("label", ""),
                        "path": p, "entry": e, "pos": pos})
    return out


# ─── model code: load, strip hijack boilerplate, keep wrapped line numbers ────
#
# model_code_turn_N.py = injected hijack boilerplate (PIL/cv2 save redirection)
# followed by the model's real code. ast_ops_parse.json line numbers are in THIS
# wrapped coordinate system, so we KEEP those numbers but only render from the
# first model-written line onward (found via raw_model_output_turn_N.txt).


def list_code_turns(run_dir):
    """[(turn:int, wrapped_code:str)] sorted by turn."""
    out = []
    if not os.path.isdir(run_dir):
        return out
    for name in os.listdir(run_dir):
        m = _CODE_FILE_RE.match(name)
        if m:
            with open(os.path.join(run_dir, name), encoding="utf-8", errors="replace") as f:
                out.append((int(m.group(1)), f.read()))
    out.sort(key=lambda x: x[0])
    return out


def load_turn_code(run_dir, turn):
    p = os.path.join(run_dir, f"model_code_turn_{turn}.py")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def _extract_code_block(raw):
    for pat in _CODE_BLOCK_PATS:
        m = pat.search(raw)
        if m:
            return m.group(1)
    return None


# Last line of the injected hijack header (model_code = header + code, see
# run_general_script_*.py `_clean_*_code`). Used as a strip boundary when the
# raw <code> block cannot be matched, so we never render hijack code as if the
# model wrote it.
_HEADER_END_PREFIXES = ('print(f"Setup error:', "print(f'Setup error:")


def _header_boundary_start(wrapped_code):
    """1-based line just after the hijack header's boundary line, or None.
    Uses the FIRST match: the header contains exactly one such line near the
    top, so first-match cannot be tripped by model code that prints the same."""
    for i, ln in enumerate(wrapped_code.splitlines(), 1):
        s = ln.strip()
        if any(s.startswith(p) for p in _HEADER_END_PREFIXES):
            return i + 1
    return None


def detect_model_start_line(run_dir, turn, wrapped_code):
    """1-based line in the wrapped file where the model's own code begins.
    Primary: match the first few non-empty lines of the model's emitted code
    block (raw_model_output_turn_N.txt) against the wrapped file. Fallback:
    the known hijack-header boundary. Last resort: 1 (show whole file)."""
    raw_path = os.path.join(run_dir, f"raw_model_output_turn_{turn}.txt")
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        block = _extract_code_block(raw)
        if block:
            blk_strip = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if blk_strip:
                target = blk_strip[:min(4, len(blk_strip))]
                ne = [(i + 1, ln.strip())
                      for i, ln in enumerate(wrapped_code.splitlines()) if ln.strip()]
                for j in range(len(ne) - len(target) + 1):
                    if [ne[j + k][1] for k in range(len(target))] == target:
                        return ne[j][0]
    boundary = _header_boundary_start(wrapped_code)
    return boundary if boundary else 1


def number_lines_from(code, start_line=1):
    """Number lines with original line numbers, rendering only line >= start_line."""
    out = []
    for i, ln in enumerate(code.splitlines(), 1):
        if i >= start_line:
            out.append(f"{i:>4}| {ln}")
    return "\n".join(out)


def render_turn_code(run_dir, turn, wrapped_code):
    """Numbered model code for a turn, hijack boilerplate stripped, wrapped line
    numbers preserved (so ast-based slice ranges stay valid)."""
    start = detect_model_start_line(run_dir, turn, wrapped_code)
    return number_lines_from(wrapped_code, start)


# ─── SaveEvent (ast_ops_parse.json) helpers ──────────────────────────────────


def load_saves_by_turn(run_dir):
    """{turn:int -> [save dict sorted by (lineno,col)]}."""
    d = load_json(os.path.join(run_dir, "ast_ops_parse.json"))
    out = {}
    if not d:
        return out
    for t in d.get("turns", []):
        out[t.get("turn")] = sorted(
            t.get("saves", []),
            key=lambda s: (s.get("lineno", 0), s.get("col", 0)),
        )
    return out


def load_ophist_by_turn(run_dir):
    """{turn:int -> {op:count}} from ast_ops_parse.json turns[].op_hist."""
    d = load_json(os.path.join(run_dir, "ast_ops_parse.json"))
    out = {}
    if not d:
        return out
    for t in d.get("turns", []):
        out[t.get("turn")] = dict(t.get("op_hist", {}) or {})
    return out


def sample_evenly(items, k):
    """Evenly sample up to k items preserving order, ENDPOINT-INCLUSIVE so the
    first and last items are always kept (the last output of a round is often
    the final/most-relevant result). (kept, truncated_bool)."""
    n = len(items)
    if k <= 0 or n <= k:
        return items, False
    if k == 1:
        return [items[-1]], True
    idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    return [items[i] for i in idx], True


def match_saves_to_gens(gens, saves):
    """gens: [{index,path,...}] IN GENERATION ORDER (image_index.json order).
    saves: [save dict] sorted by lineno (source order).
    Returns (matched, modes) parallel to gens.
    matched[i] = save dict or None; modes[i] in {standard_index, ordinal, unmatched}.

    Matching (plan §3.3):
      1) standard-named saves -> gen with same numeric image_index (robust,
         order-independent, by construction of the filename).
      2) remaining saves <-> remaining gens by order, ONLY when the counts are
         equal (clean straight-line case). If counts differ (loops / conditional
         saves / clobber / exceptions), leave the remainder unmatched rather than
         guess a wrong slice — the judge still gets the full turn code."""
    matched = [None] * len(gens)
    modes = ["unmatched"] * len(gens)
    used = set()
    idx_to_pos = {g["index"]: i for i, g in enumerate(gens)}

    for si, s in enumerate(saves):
        if s.get("is_standard_name") and s.get("image_index") in idx_to_pos:
            pos = idx_to_pos[s["image_index"]]
            if matched[pos] is None:
                matched[pos] = s
                modes[pos] = "standard_index"
                used.add(si)

    rem_saves = [s for si, s in enumerate(saves) if si not in used]
    rem_pos = [i for i in range(len(gens)) if matched[i] is None]
    if len(rem_saves) == len(rem_pos):
        for s, pos in zip(rem_saves, rem_pos):
            matched[pos] = s
            modes[pos] = "ordinal"
    return matched, modes


def col_label(i):
    """0->A, 25->Z, 26->AA, ... (Excel-style; no cap, fixes >25 candidates)."""
    s = ""
    i += 1
    while i > 0:
        i, r = divmod(i - 1, 26)
        s = chr(ord("A") + r) + s
    return s


def slice_bounds(saves, save):
    """(start_exclusive, end_inclusive) source-line range for `save` within its
    turn: from the previous save's lineno to this save's lineno.  (plan §3.3)"""
    end = save.get("lineno", 0)
    prev = 0
    for other in saves:
        ol = other.get("lineno", 0)
        if prev < ol < end:
            prev = ol
    return prev, end
