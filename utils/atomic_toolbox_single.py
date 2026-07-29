from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from atomic_state import AtomicState

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

if HAS_CV2:
    # Fail-fast: if the OpenCV build can't round-trip 16U PNGs, the
    # peak_local_max sidecar contract is broken and watershed will silently
    # see truncated labels. Use NamedTemporaryFile to keep multi-process
    # imports race-free.
    _probe = np.array([[12345]], dtype=np.uint16)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as _probe_handle:
        _probe_path = Path(_probe_handle.name)
    try:
        if not cv2.imwrite(str(_probe_path), _probe):
            raise RuntimeError(
                "OpenCV build lacks 16U PNG codec; "
                "peak_local_max/watershed marker path will not work."
            )
        _read = cv2.imread(str(_probe_path), cv2.IMREAD_UNCHANGED)
        if (
            _read is None
            or _read.dtype != np.uint16
            or int(_read[0, 0]) != 12345
        ):
            raise RuntimeError(
                "OpenCV build lacks 16U PNG codec; "
                "peak_local_max/watershed marker path will not work. "
                f"(round-trip yielded dtype={getattr(_read, 'dtype', None)} "
                f"val={None if _read is None else int(_read[0, 0])})"
            )
    finally:
        if _probe_path.exists():
            _probe_path.unlink()
    del _probe, _probe_path

def _open(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_image(image_input: str) -> Image.Image:
    """Load a local image path for template_match and similar tools."""
    if image_input.startswith("file://"):
        image_input = image_input[len("file://"):]
    path = Path(image_input)
    if not path.exists():
        raise ValueError(f"Image file not found: {image_input}")
    return Image.open(path).convert("RGB")


def _require_cv2():
    if not HAS_CV2 or cv2 is None:
        raise ImportError("atomic_toolbox_single requires OpenCV (`cv2`) for single-image tool execution.")
    return cv2


def _load_cv_bgr(path: Path) -> np.ndarray:
    cv = _require_cv2()
    cv_img = cv.imread(str(path), cv.IMREAD_COLOR)
    if cv_img is None:
        raise ValueError(f"Failed to load image: {path}")
    return cv_img


def _save_cv_image(cv_img: np.ndarray, out_path: Path) -> List[int]:
    cv = _require_cv2()
    if cv_img.ndim == 2:
        pil_img = Image.fromarray(cv_img).convert("RGB")
    elif cv_img.ndim == 3 and cv_img.shape[2] == 3:
        pil_img = Image.fromarray(cv.cvtColor(cv_img, cv.COLOR_BGR2RGB))
    elif cv_img.ndim == 3 and cv_img.shape[2] == 4:
        pil_img = Image.fromarray(cv.cvtColor(cv_img, cv.COLOR_BGRA2RGBA)).convert("RGB")
    else:
        raise ValueError(f"Unsupported image shape returned from OpenCV op: {cv_img.shape}")
    pil_img.save(out_path, "PNG")
    return list(pil_img.size)


def _split_message_info(message: str) -> Tuple[str, Dict[str, Any]]:
    if "INFO:" not in message:
        return message.strip(), {}
    prefix, suffix = message.rsplit("INFO:", 1)
    suffix = suffix.strip()
    try:
        return prefix.strip(), json.loads(suffix)
    except json.JSONDecodeError:
        return message.strip(), {}

def _normalize_required(required: List[str]) -> List[str]:
    out: List[str] = []
    for item in required:
        if item not in out:
            out.append(item)
    return out


def _save_markers_png(markers: np.ndarray, out_path: Path) -> List[int]:
    """16U single-channel PNG saver for cv2.watershed seed markers.

    Caller guarantees markers.min() >= 0 (no -1, no post-watershed labels) and
    markers.max() <= 65535. Raises ValueError otherwise so the caller can
    surface a friendly error.
    """
    cv = _require_cv2()
    if markers.ndim != 2:
        raise ValueError(
            f"[peak_local_max] markers must be 2-D, got shape {markers.shape}."
        )
    if markers.dtype != np.uint16:
        m_min = int(markers.min()) if markers.size else 0
        m_max = int(markers.max()) if markers.size else 0
        if m_min < 0 or m_max > 65535:
            raise ValueError(
                f"[peak_local_max] markers contain out-of-range labels "
                f"[{m_min},{m_max}]; expected uint16 range."
            )
        markers = markers.astype(np.uint16)
    if not cv.imwrite(str(out_path), markers):
        raise IOError(f"[peak_local_max] failed to write markers PNG: {out_path}")
    h, w = markers.shape[:2]
    return [w, h]


def _load_markers_png(path: Path) -> Tuple[np.ndarray, Optional[str]]:
    """Read markers PNG. Returns (markers_int32, warning_or_None).

    16U is preferred. 8U fallback is tolerated for *explicit external* markers
    PNGs (third-party producers). 3-channel input is rejected because the only
    in-house producer (_peak_local_max sidecar) is always 16U single-channel
    -- receiving 3-channel here means the wrong file was passed in.
    Always returns int32 ready for cv2.watershed.
    """
    cv = _require_cv2()
    img = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"[watershed] cannot read markers PNG: {path}")
    if img.ndim == 3:
        raise ValueError(
            f"[watershed] markers PNG at {path} is 3-channel; "
            f"sidecar produced by peak_local_max must be 16U single-channel. "
            f"Check the producer / path."
        )
    warning: Optional[str] = None
    if img.dtype == np.uint8:
        warning = (
            f"markers PNG at {path} is 8-bit; max 254 seeds supported "
            f"(external producer detected)."
        )
    elif img.dtype != np.uint16:
        warning = (
            f"markers PNG at {path} has unusual dtype {img.dtype}; coercing to int32."
        )
    return img.astype(np.int32), warning


def _make_viz_for_peaks(
    mask: np.ndarray,
    peaks_yx: List[Tuple[int, int]],
) -> np.ndarray:
    """Return 8U BGR visualization: gray mask + red dots at peaks + 'peaks=N' label.

    This helper does not write to disk; callers (tool_peak_local_max) drive
    the unified `_save_cv_image` saver so the visualization stays consistent
    with the rest of the toolbox.
    """
    cv = _require_cv2()
    if mask.ndim != 2:
        raise ValueError(f"[peak_local_max] mask must be 2-D, got {mask.shape}.")
    base = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)  # 0/255 -> grey BGR
    for (y, x) in peaks_yx:
        cv.circle(base, (int(x), int(y)), 2, (0, 0, 255), -1)  # red BGR
    cv.putText(
        base, f"peaks={len(peaks_yx)}", (8, 24),
        cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv.LINE_AA,
    )
    return base


def _build_hsv_palette(n: int) -> np.ndarray:
    """Build an Nx3 BGR palette evenly distributed on the HSV hue ring.

    Avoids RNG (deterministic) and avoids matplotlib (no new dependency).
    Saturation/value fixed for legibility on dark and light backgrounds.
    """
    if n <= 0:
        return np.zeros((0, 3), dtype=np.uint8)
    hsv = np.zeros((n, 1, 3), dtype=np.uint8)
    hsv[:, 0, 0] = np.linspace(0, 179, n, endpoint=False).astype(np.uint8)
    hsv[:, 0, 1] = 200
    hsv[:, 0, 2] = 230
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(-1, 3)
    return bgr


def _colorize_watershed(cv_img: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Render marker-based watershed labels for VLM visual inspection.

    - Background (label==1) -> dim grey; watershed line (label==-1) -> red.
    - Other regions get a stable HSV-evenly-spaced colour (no RNG; see
      `_build_hsv_palette`).
    - Region centroids get the integer label drawn on top.
    - Top-left corner shows `count=N` (region count excluding -1 and 1).
    """
    cv = _require_cv2()
    h, w = labels.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    unique = sorted(int(l) for l in np.unique(labels))
    region_labels = [l for l in unique if l not in (-1, 1)]
    palette = _build_hsv_palette(len(region_labels))
    for i, l in enumerate(region_labels):
        out[labels == l] = palette[i]
    out[labels == 1] = (60, 60, 60)
    out[labels == -1] = (0, 0, 255)
    for l in region_labels:
        ys, xs = np.where(labels == l)
        if ys.size == 0:
            continue
        cy = int(ys.mean()); cx = int(xs.mean())
        cv.putText(
            out, str(l), (cx, cy),
            cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv.LINE_AA,
        )
    cv.putText(
        out, f"count={len(region_labels)}", (8, 24),
        cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv.LINE_AA,
    )
    return out

def _parse_bgr_color(value, default=(0, 255, 0)):
    """
    Normalize a color value to a BGR tuple with integer components.
    """
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            b, g, r = [int(max(0, min(255, v))) for v in value]
            return (b, g, r)
        except (TypeError, ValueError):
            pass
    return tuple(default)

def _parse_color_range(params: Dict, colorspace: str = "hsv"):
    """
    Parse lower/upper bounds for inRange. Expects lists of 3 ints.
    """
    colorspace = str(colorspace).lower()
    if colorspace not in {"hsv", "bgr"}:
        raise ValueError("colorspace must be 'hsv' or 'bgr'.")
    lower = params.get("lower", None)
    upper = params.get("upper", None)
    if not (isinstance(lower, (list, tuple)) and isinstance(upper, (list, tuple)) and len(lower) == 3 and len(upper) == 3):
        raise ValueError("lower and upper must be lists of three integers, e.g., lower:[0,50,50], upper:[10,255,255]")

    max_values = [179, 255, 255] if colorspace == "hsv" else [255, 255, 255]

    def _validate_bound(bound, name: str):
        values = []
        for idx, value in enumerate(bound):
            if isinstance(value, bool):
                raise ValueError(f"{name}[{idx}] must be an integer, got {value!r}.")
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}[{idx}] must be an integer, got {value!r}.") from exc
            if not np.isfinite(numeric) or not numeric.is_integer():
                raise ValueError(f"{name}[{idx}] must be an integer, got {value!r}.")
            intval = int(numeric)
            if intval < 0 or intval > max_values[idx]:
                ranges = "H in 0-179 and S/V in 0-255" if colorspace == "hsv" else "B/G/R in 0-255"
                raise ValueError(f"{name}[{idx}]={intval} is out of range for {colorspace.upper()} ({ranges}).")
            values.append(intval)
        return values

    lower_values = _validate_bound(lower, "lower")
    upper_values = _validate_bound(upper, "upper")
    channel_names = ["H", "S", "V"] if colorspace == "hsv" else ["B", "G", "R"]
    for idx, (lower_value, upper_value) in enumerate(zip(lower_values, upper_values)):
        if lower_value > upper_value:
            raise ValueError(
                f"lower[{idx}]={lower_value} must be <= upper[{idx}]={upper_value} "
                f"for {colorspace.upper()} channel {channel_names[idx]}."
            )
    return np.array(lower_values, dtype=np.uint8), np.array(upper_values, dtype=np.uint8)

def _colorspace(cv_img, mode: str):
    mode = mode.lower()
    if mode == "gray":
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "Converted to grayscale."
    if mode == "hsv":
        hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
        return hsv, "Converted to HSV."
    if mode == "lab":
        lab = cv2.cvtColor(cv_img, cv2.COLOR_BGR2LAB)
        return lab, "Converted to LAB."
    raise ValueError("colorspace mode must be one of: gray, hsv, lab.")

def _resize(cv_img, params: Dict):
    h_orig, w_orig = cv_img.shape[:2]
    preset = params.get("preset")
    target = None
    scale = params.get("scale")
    if scale is not None:
        try:
            scale = float(scale)
        except (TypeError, ValueError):
            raise ValueError(f"resize scale must be a positive number, got {scale}.")
        if scale <= 0:
            raise ValueError(f"resize scale must be positive, got {scale}.")
        target = (int(round(w_orig * scale)), int(round(h_orig * scale)))
        if target[0] <= 0 or target[1] <= 0:
            raise ValueError(f"resize scale produced invalid target size {target}.")
        if target[0] > 10000 or target[1] > 10000:
            raise ValueError(
                f"scaled size should not exceed 10000 pixels to prevent memory issues, got {target[0]}x{target[1]}."
            )
    elif preset:
        preset = str(preset).lower()
        if preset == "half":
            scale = 0.5
        elif preset == "double":
            scale = 2.0
        else:
            raise ValueError("resize preset must be one of: half, double.")
        # Allow any scale value decided by the model
        target = (int(w_orig * scale), int(h_orig * scale))
    else:
        width = int(params.get("width", 0))
        height = int(params.get("height", 0))
        # Allow any positive size, but add reasonable bounds to prevent memory issues
        if width <= 0 or height <= 0:
            raise ValueError(f"width and height must be positive integers, got width={width}, height={height}.")
        if width > 10000 or height > 10000:
            raise ValueError(f"width and height should not exceed 10000 pixels to prevent memory issues, got width={width}, height={height}.")
        target = (width, height)
    resized = cv2.resize(cv_img, target, interpolation=cv2.INTER_LINEAR)
    info = {
        "original_size": [w_orig, h_orig],
        "new_size": [target[0], target[1]],
        "scale": [target[0] / w_orig, target[1] / h_orig],
    }
    msg = f"Resized from {w_orig}x{h_orig} to {target[0]}x{target[1]}. INFO: {json.dumps(info)}"
    return resized, msg

def _rotate(cv_img, angle: float):
    """
    Rotate image by arbitrary angle (in degrees, clockwise).
    Uses cv2.getRotationMatrix2D and cv2.warpAffine for arbitrary angles.
    """
    angle = float(angle) if angle is not None else 0.0
    
    if angle == 0:
        return cv_img, "No rotation applied (angle=0)."
    
    h, w = cv_img.shape[:2]
    center = (w / 2, h / 2)
    
    # Get rotation matrix
    # Note: OpenCV rotates counter-clockwise for positive angles,
    # so we negate the angle to make it clockwise
    rotation_matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
    
    # Calculate new bounding box size to fit rotated image
    abs_cos = abs(rotation_matrix[0, 0])
    abs_sin = abs(rotation_matrix[0, 1])

    new_w = int(h * abs_sin + w * abs_cos)
    new_h = int(h * abs_cos + w * abs_sin)

    # Adjust rotation matrix to account for translation
    rotation_matrix[0, 2] += new_w / 2 - center[0]
    rotation_matrix[1, 2] += new_h / 2 - center[1]

    # Perform rotation
    rotated = cv2.warpAffine(cv_img, rotation_matrix, (new_w, new_h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0))

    info = {
        "angle": angle,
        "center": [center[0], center[1]],
        "original_size": [w, h],
        "rotated_size": [new_w, new_h]
    }
    msg = f"Rotated by {angle} degrees clockwise. INFO: {json.dumps(info)}"
    return rotated, msg

def _translate(cv_img, params: dict):
    """
    Translate (shift) the image in the specified direction by a custom distance.

    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "direction": "left", "right", "up", or "down"
            - "distance": optional custom distance in pixels (default: 32)

    Returns:
        Tuple of (translated_image, message)
    """
    direction = str(params.get("direction", "right")).lower()

    # Get custom distance or use default
    distance = params.get("distance")
    if distance is not None:
        try:
            distance = int(distance)
            if distance < 0:
                raise ValueError(f"distance must be non-negative, got {distance}.")
            if distance > 10000:
                raise ValueError(f"distance should not exceed 10000 pixels, got {distance}.")
        except (TypeError, ValueError) as e:
            raise ValueError(f"distance must be a non-negative integer: {e}")
    else:
        # Use default 32 pixels if not specified
        distance = 32

    # Calculate dx, dy based on direction
    if direction == "left":
        dx, dy = -distance, 0
    elif direction == "right":
        dx, dy = distance, 0
    elif direction == "up":
        dx, dy = 0, -distance
    elif direction == "down":
        dx, dy = 0, distance
    else:
        raise ValueError(f"direction must be one of: left, right, up, down. Got: {direction}")

    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = cv_img.shape[:2]
    shifted = cv2.warpAffine(cv_img, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    info = {
        "direction": direction,
        "distance": distance,
        "translation": [int(dx), int(dy)],
        "total_pixels": abs(dx) + abs(dy)
    }
    msg = f"Translated {direction} by {distance} pixels. INFO: {json.dumps(info)}"
    return shifted, msg

def _flip(cv_img, direction: str):
    direction = direction.lower()
    flip_code = 1 if direction == "horizontal" else 0 if direction == "vertical" else -1 if direction == "both" else None
    if flip_code is None:
        raise ValueError("flip direction must be horizontal, vertical, or both.")
    flipped = cv2.flip(cv_img, flip_code)
    return flipped, f"Flipped image {direction}."

def _autocontrast(cv_img, params: Dict = None):
    """
    Apply automatic contrast stretching with optional percentile cutoff.

    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "cutoff": percentage to clip from each end of the histogram per channel (default: 0)

    Returns:
        Tuple of (processed_image, message)
    """
    if params is None:
        params = {}

    try:
        cutoff = float(params.get("cutoff", 0))
    except (TypeError, ValueError):
        raise ValueError("cutoff must be a number.")
    cutoff = max(0.0, min(49.0, cutoff))

    result = np.empty_like(cv_img)
    channel_ranges = []
    for ch in range(cv_img.shape[2]):
        channel = cv_img[:, :, ch].astype(np.float32)
        lo = float(np.percentile(channel, cutoff))
        hi = float(np.percentile(channel, 100.0 - cutoff))
        if hi <= lo + 1e-6:
            result[:, :, ch] = cv_img[:, :, ch]
        else:
            stretched = (channel - lo) * 255.0 / (hi - lo)
            result[:, :, ch] = np.clip(stretched, 0.0, 255.0).astype(np.uint8)
        channel_ranges.append({"channel": ch, "low": lo, "high": hi})

    info = {"cutoff": cutoff, "channel_ranges": channel_ranges}
    msg = f"Applied autocontrast with cutoff={cutoff}. INFO: {json.dumps(info)}"
    return result, msg

def _sharpen(cv_img, params: Dict = None):
    """
    Sharpen the image using an unsharp-mask style blend.

    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "strength": sharpening strength (default: 1.0, range: 0-5)

    Returns:
        Tuple of (processed_image, message)
    """
    if params is None:
        params = {}

    try:
        strength = float(params.get("strength", 1.0))
    except (TypeError, ValueError):
        raise ValueError("strength must be a number.")
    strength = max(0.0, min(5.0, strength))

    if strength == 0.0:
        return cv_img.copy(), "No sharpening applied (strength=0)."

    blurred = cv2.GaussianBlur(cv_img, (0, 0), 1.0)
    sharpened = cv2.addWeighted(cv_img, 1.0 + strength, blurred, -strength, 0.0)
    info = {"strength": strength}
    msg = f"Applied sharpening with strength={strength}. INFO: {json.dumps(info)}"
    return sharpened, msg

def _invert(cv_img, params: Dict = None):
    """
    Invert image colors.
    """
    inverted = cv2.bitwise_not(cv_img)
    return inverted, "Inverted image colors."

def _blur(cv_img, params: Dict):
    method = str(params.get("method", "gaussian")).lower()
    
    if method == "average" or method == "avg":
        ksize = int(params.get("ksize", 5))
        # Kernel size must be odd and positive, limit to reasonable range
        if ksize < 3 or ksize > 51:
            raise ValueError(f"Average blur ksize must be between 3 and 51, got {ksize}.")
        if ksize % 2 == 0:
            ksize += 1  # Make it odd
        blurred = cv2.blur(cv_img, (ksize, ksize))
        info = {"method": "average", "ksize": ksize}
        msg = f"Applied average blur {ksize}x{ksize}. INFO: {json.dumps(info)}"
        return blurred, msg
    
    elif method == "gaussian":
        ksize = int(params.get("ksize", 5))
        sigma_x = float(params.get("sigma_x", 0))
        sigma_y = float(params.get("sigma_y", 0))
        # Kernel size must be odd and positive, limit to reasonable range
        if ksize < 3 or ksize > 51:
            raise ValueError(f"Gaussian blur ksize must be between 3 and 51, got {ksize}.")
        if ksize % 2 == 0:
            ksize += 1  # Make it odd
        # Limit sigma values
        if sigma_x < 0 or sigma_x > 10:
            raise ValueError(f"Gaussian blur sigma_x must be between 0 and 10, got {sigma_x}.")
        if sigma_y < 0 or sigma_y > 10:
            raise ValueError(f"Gaussian blur sigma_y must be between 0 and 10, got {sigma_y}.")
        blurred = cv2.GaussianBlur(cv_img, (ksize, ksize), sigma_x, sigma_y)
        info = {"method": "gaussian", "ksize": ksize, "sigma_x": sigma_x, "sigma_y": sigma_y}
        msg = f"Applied Gaussian blur {ksize}x{ksize} (sigma_x={sigma_x}, sigma_y={sigma_y}). INFO: {json.dumps(info)}"
        return blurred, msg
    
    elif method == "median":
        ksize = int(params.get("ksize", 5))
        # Kernel size must be odd and positive, limit to reasonable range
        if ksize < 3 or ksize > 51:
            raise ValueError(f"Median blur ksize must be between 3 and 51, got {ksize}.")
        if ksize % 2 == 0:
            ksize += 1  # Make it odd
        blurred = cv2.medianBlur(cv_img, ksize)
        info = {"method": "median", "ksize": ksize}
        msg = f"Applied median blur k={ksize}. INFO: {json.dumps(info)}"
        return blurred, msg
    
    elif method == "bilateral":
        d = int(params.get("d", 9))
        sigma_color = float(params.get("sigma_color", 75))
        sigma_space = float(params.get("sigma_space", 75))
        # Limit parameters to reasonable ranges
        if d < 1 or d > 50:
            raise ValueError(f"Bilateral filter d must be between 1 and 50, got {d}.")
        if sigma_color < 1 or sigma_color > 200:
            raise ValueError(f"Bilateral filter sigma_color must be between 1 and 200, got {sigma_color}.")
        if sigma_space < 1 or sigma_space > 200:
            raise ValueError(f"Bilateral filter sigma_space must be between 1 and 200, got {sigma_space}.")
        blurred = cv2.bilateralFilter(cv_img, d, sigma_color, sigma_space)
        info = {"method": "bilateral", "d": d, "sigma_color": sigma_color, "sigma_space": sigma_space}
        msg = f"Applied bilateral filter (d={d}, sigma_color={sigma_color}, sigma_space={sigma_space}). INFO: {json.dumps(info)}"
        return blurred, msg
    
    else:
        raise ValueError(f"Blur method must be one of: average, gaussian, median, bilateral. Got: {method}.")

def _threshold(cv_img, params: Dict = None):
    """
    Apply thresholding to create a binary image.
    
    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "mode": "binary", "otsu", "adaptive_mean", or "adaptive_gaussian" (default: "otsu")
            - "invert": bool, whether to invert the result (default: False)
            - "color_mode": "grayscale" (default) or "bgr" (process each channel separately)
            - "threshold_value": int for binary mode (default: 127, range: 0-255)
            - "adaptive_block_size": int for adaptive modes (default: 11, must be odd)
            - "adaptive_constant": int for adaptive modes (default: 2)
            - "channels": list of channel indices for BGR mode (default: [0, 1, 2])
    
    Returns:
        Tuple of (thresholded_image, message)
    """
    if params is None:
        params = {}
    
    mode = str(params.get("mode", "otsu")).lower()
    invert = bool(params.get("invert", False))
    color_mode = str(params.get("color_mode", "grayscale")).lower()
    
    if mode not in ["binary", "binary_inv", "trunc", "tozero", "otsu", "adaptive_mean", "adaptive_gaussian"]:
        raise ValueError("threshold mode must be binary, binary_inv, trunc, tozero, otsu, adaptive_mean, or adaptive_gaussian.")
    
    if color_mode == "grayscale":
        # Convert to grayscale and apply threshold
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        
        if mode == "binary":
            threshold_value = int(params.get("threshold_value", 127))
            threshold_value = max(0, min(255, threshold_value))
            threshold_val, th = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
        elif mode == "binary_inv":
            threshold_value = int(params.get("threshold_value", 127))
            threshold_value = max(0, min(255, threshold_value))
            threshold_val, th = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY_INV)
        elif mode == "trunc":
            threshold_value = int(params.get("threshold_value", 127))
            threshold_value = max(0, min(255, threshold_value))
            threshold_val, th = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_TRUNC)
        elif mode == "tozero":
            threshold_value = int(params.get("threshold_value", 127))
            threshold_value = max(0, min(255, threshold_value))
            threshold_val, th = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_TOZERO)
        elif mode == "otsu":
            threshold_val, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif mode == "adaptive_mean":
            block_size = int(params.get("adaptive_block_size", 11))
            if block_size % 2 == 0:
                block_size += 1
            block_size = max(3, min(block_size, 101))
            constant = int(params.get("adaptive_constant", 2))
            threshold_val = -1
            th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, constant)
        elif mode == "adaptive_gaussian":
            block_size = int(params.get("adaptive_block_size", 11))
            if block_size % 2 == 0:
                block_size += 1
            block_size = max(3, min(block_size, 101))
            constant = int(params.get("adaptive_constant", 2))
            threshold_val = -1
            th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, constant)
        
        if invert:
            th = 255 - th
        
        white_pixels = int(np.sum(th == 255))
        total_pixels = th.size
        info = {
            "mode": mode,
            "color_mode": "grayscale",
            "threshold": float(threshold_val) if 'threshold_val' in locals() else -1.0,
            "white_pixels": white_pixels,
            "white_ratio": float(white_pixels) / total_pixels,
            "invert": invert
        }
        msg = f"Applied {mode} threshold (grayscale mode). INFO: {json.dumps(info)}"
        return cv2.cvtColor(th, cv2.COLOR_GRAY2BGR), msg
    
    elif color_mode == "bgr":
        # Apply threshold to each BGR channel separately
        channels = params.get("channels", [0, 1, 2])
        result = cv_img.copy()
        
        if mode == "binary":
            threshold_value = int(params.get("threshold_value", 127))
            threshold_value = max(0, min(255, threshold_value))
            for ch in channels:
                if 0 <= ch < 3:
                    _, result[:, :, ch] = cv2.threshold(cv_img[:, :, ch], threshold_value, 255, cv2.THRESH_BINARY)
        elif mode == "binary_inv":
            threshold_value = int(params.get("threshold_value", 127))
            threshold_value = max(0, min(255, threshold_value))
            for ch in channels:
                if 0 <= ch < 3:
                    _, result[:, :, ch] = cv2.threshold(cv_img[:, :, ch], threshold_value, 255, cv2.THRESH_BINARY_INV)
        elif mode == "trunc":
            threshold_value = int(params.get("threshold_value", 127))
            threshold_value = max(0, min(255, threshold_value))
            for ch in channels:
                if 0 <= ch < 3:
                    _, result[:, :, ch] = cv2.threshold(cv_img[:, :, ch], threshold_value, 255, cv2.THRESH_TRUNC)
        elif mode == "tozero":
            threshold_value = int(params.get("threshold_value", 127))
            threshold_value = max(0, min(255, threshold_value))
            for ch in channels:
                if 0 <= ch < 3:
                    _, result[:, :, ch] = cv2.threshold(cv_img[:, :, ch], threshold_value, 255, cv2.THRESH_TOZERO)
        elif mode == "otsu":
            for ch in channels:
                if 0 <= ch < 3:
                    _, result[:, :, ch] = cv2.threshold(cv_img[:, :, ch], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif mode == "adaptive_mean":
            block_size = int(params.get("adaptive_block_size", 11))
            if block_size % 2 == 0:
                block_size += 1
            block_size = max(3, min(block_size, 101))
            constant = int(params.get("adaptive_constant", 2))
            for ch in channels:
                if 0 <= ch < 3:
                    result[:, :, ch] = cv2.adaptiveThreshold(cv_img[:, :, ch], 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, constant)
        elif mode == "adaptive_gaussian":
            block_size = int(params.get("adaptive_block_size", 11))
            if block_size % 2 == 0:
                block_size += 1
            block_size = max(3, min(block_size, 101))
            constant = int(params.get("adaptive_constant", 2))
            for ch in channels:
                if 0 <= ch < 3:
                    result[:, :, ch] = cv2.adaptiveThreshold(cv_img[:, :, ch], 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, constant)
        
        if invert:
            result = 255 - result
        
        white_pixels = int(np.sum(result == 255))
        total_pixels = result.size
        info = {
            "mode": mode,
            "color_mode": "bgr",
            "channels": channels,
            "white_pixels": white_pixels,
            "white_ratio": float(white_pixels) / total_pixels,
            "invert": invert
        }
        msg = f"Applied {mode} threshold to BGR channels {channels}. INFO: {json.dumps(info)}"
        return result, msg
    
    else:
        raise ValueError("color_mode must be 'grayscale' or 'bgr'.")

def _morphology(cv_img, params: Dict = None):
    """
    Apply morphological operations (erode, dilate, open, close).
    
    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "op": "erode", "dilate", "open", or "close" (default: "open")
            - "kernel_size": int, kernel size (default: 3, range: 3-21, must be odd)
            - "iterations": int, number of iterations (default: 1, range: 1-10)
            - "kernel_shape": "rect" or "ellipse" (default: "rect")
    
    Returns:
        Tuple of (morphed_image, message)
    """
    if params is None:
        params = {}
    
    op = str(params.get("op", "open")).lower()
    kernel_size = int(params.get("kernel_size", 3))
    iterations = int(params.get("iterations", 1))
    kernel_shape = str(params.get("kernel_shape", "rect")).lower()
    
    # Validate and adjust kernel size
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel_size = max(3, min(kernel_size, 21))
    
    # Validate iterations
    iterations = max(1, min(int(iterations), 10))
    
    # Create kernel
    if kernel_shape == "ellipse":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    elif kernel_shape == "rect":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    else:
        raise ValueError("kernel_shape must be 'rect' or 'ellipse'.")
    
    # Apply morphological operation
    if op == "erode":
        res = cv2.erode(cv_img, kernel, iterations=iterations)
    elif op == "dilate":
        res = cv2.dilate(cv_img, kernel, iterations=iterations)
    elif op == "open":
        res = cv2.morphologyEx(cv_img, cv2.MORPH_OPEN, kernel, iterations=iterations)
    elif op == "close":
        res = cv2.morphologyEx(cv_img, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    else:
        raise ValueError("morphology op must be 'erode', 'dilate', 'open', or 'close'.")
    
    info = {
        "op": op,
        "kernel_size": kernel_size,
        "kernel_shape": kernel_shape,
        "iterations": iterations
    }
    return res, f"Applied {op} with {kernel_shape} kernel {kernel_size}x{kernel_size} for {iterations} iterations. INFO: {json.dumps(info)}"

def _gradients(cv_img, mode: str):
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    mode = mode.lower()
    if mode == "sobel_x":
        grad = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    elif mode == "sobel_y":
        grad = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    elif mode == "laplacian":
        grad = cv2.Laplacian(gray, cv2.CV_64F)
    else:
        raise ValueError("gradient mode must be sobel_x, sobel_y, or laplacian.")
    grad_abs = cv2.convertScaleAbs(grad)
    return cv2.cvtColor(grad_abs, cv2.COLOR_GRAY2BGR), f"Computed {mode} gradient."

def _canny(cv_img, params: Dict = None):
    """
    Detect edges using Canny edge detector.
    
    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "preset": "low", "medium", or "high" (default: "medium")
            - "threshold_low": int for custom low threshold (overrides preset)
            - "threshold_high": int for custom high threshold (overrides preset)
            - "color_mode": "grayscale" (default) or "bgr" (process each channel separately)
            - "channels": list of channel indices for BGR mode (default: [0, 1, 2])
    
    Returns:
        Tuple of (edge_image, message)
    """
    if params is None:
        params = {}
    
    color_mode = str(params.get("color_mode", "grayscale")).lower()
    
    # Get thresholds
    preset = str(params.get("preset", "medium")).lower()
    if "threshold_low" in params and "threshold_high" in params:
        low = int(params.get("threshold_low", 100))
        high = int(params.get("threshold_high", 200))
        low = max(0, min(255, low))
        high = max(0, min(255, high))
        if low > high:
            low, high = high, low
        preset_name = "custom"
    else:
        # Use preset values as defaults, but allow model to override
        preset_defaults = {
            "low": (50, 100),
            "medium": (100, 200),
            "high": (150, 250),
        }
        if preset in preset_defaults:
            low, high = preset_defaults[preset]
            preset_name = preset
        else:
            # If preset is invalid, use medium as default
            low, high = preset_defaults.get("medium", (100, 200))
            preset_name = "medium (default)"
    
    if color_mode == "grayscale":
        # Convert to grayscale and apply Canny
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, low, high)
        edge_pixels = int(np.count_nonzero(edges))
        total_pixels = edges.size
        ratio = edge_pixels / total_pixels if total_pixels else 0
        info = {
            "preset": preset_name,
            "color_mode": "grayscale",
            "thresholds": [low, high],
            "edge_pixels": edge_pixels,
            "edge_ratio": float(ratio)
        }
        msg = f"Applied Canny edges ({low}, {high}) in grayscale mode. INFO: {json.dumps(info)}"
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), msg
    
    elif color_mode == "bgr":
        # Apply Canny to each BGR channel separately
        channels = params.get("channels", [0, 1, 2])
        result = np.zeros_like(cv_img)
        total_edge_pixels = 0
        
        for ch in channels:
            if 0 <= ch < 3:
                edges = cv2.Canny(cv_img[:, :, ch], low, high)
                result[:, :, ch] = edges
                total_edge_pixels += int(np.count_nonzero(edges))
        
        total_pixels = result.size
        ratio = total_edge_pixels / total_pixels if total_pixels else 0
        info = {
            "preset": preset_name,
            "color_mode": "bgr",
            "channels": channels,
            "thresholds": [low, high],
            "edge_pixels": total_edge_pixels,
            "edge_ratio": float(ratio)
        }
        msg = f"Applied Canny edges ({low}, {high}) to BGR channels {channels}. INFO: {json.dumps(info)}"
        return result, msg
    
    else:
        raise ValueError("color_mode must be 'grayscale' or 'bgr'.")

def _pyramid(cv_img, mode: str):
    h_orig, w_orig = cv_img.shape[:2]
    mode = mode.lower()
    if mode == "pyr_down":
        resized = cv2.pyrDown(cv_img)
        h_new, w_new = resized.shape[:2]
        info = {"mode": mode, "original_size": [w_orig, h_orig], "new_size": [w_new, h_new]}
        msg = f"Pyramid downsample (1 level). INFO: {json.dumps(info)}"
        return resized, msg
    if mode == "pyr_up":
        resized = cv2.pyrUp(cv_img)
        h_new, w_new = resized.shape[:2]
        info = {"mode": mode, "original_size": [w_orig, h_orig], "new_size": [w_new, h_new]}
        msg = f"Pyramid upsample (1 level). INFO: {json.dumps(info)}"
        return resized, msg
    raise ValueError("pyramid mode must be pyr_down or pyr_up.")

def _find_and_rank_contours(cv_img, params: Dict):
    """
    Detect contours and select a subset based on rank or max_contours.
    Returns (all_contours, selected_records, info_dict).
    """
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    canny_low = int(params.get("canny_low", 100))
    canny_high = int(params.get("canny_high", 200))
    edges = cv2.Canny(gray, canny_low, canny_high)

    mode = str(params.get("mode", "external")).lower()
    retrieval = cv2.RETR_EXTERNAL if mode == "external" else cv2.RETR_LIST
    contours, _ = cv2.findContours(edges, retrieval, cv2.CHAIN_APPROX_SIMPLE)

    contour_records = []
    for idx, c in enumerate(contours):
        x, y, w, h = cv2.boundingRect(c)
        area = float(cv2.contourArea(c))
        contour_records.append(
            {
                "index": idx,
                "contour": c,
                "area": area,
                "bbox": {
                    "x": int(x),
                    "y": int(y),
                    "width": int(w),
                    "height": int(h)
                }
            }
        )
    contour_records.sort(key=lambda x: x["area"], reverse=True)

    rank = params.get("rank")
    try:
        max_contours = int(params.get("max_contours", 20))
    except (TypeError, ValueError):
        max_contours = 20

    if rank is not None:
        try:
            rank = int(rank)
        except (TypeError, ValueError):
            rank = 1
        if rank < 1 or rank > len(contour_records):
            rank = 1
        selected = contour_records[rank - 1: rank] if contour_records else []
    else:
        selected = contour_records[:max_contours] if max_contours > 0 else contour_records

    selected_info = [
        {
            "index": rec["index"],
            "area": rec["area"],
            "bbox": rec["bbox"],
        }
        for rec in selected
    ]
    info = {
        "total_contours": len(contours),
        "returned_contours": len(selected),
        "mode": mode,
        "canny": {"low": int(canny_low), "high": int(canny_high)},
        "contours": selected_info
    }
    return contours, selected, info

def _contours(cv_img, params: Dict):
    """
    Finds contours in the image with configurable parameters.
    Parameters:
        mode: "external" or "list" (default: "external")
        canny_low: Canny edge detection low threshold (default: 100)
        canny_high: Canny edge detection high threshold (default: 200)
        rank: Return specific contour by rank (1 = largest, default: None = return all up to max_contours)
        max_contours: Maximum number of contours to return (default: 20)
    """
    contours, selected, info = _find_and_rank_contours(cv_img, params)
    canvas = cv_img.copy()
    if contours:
        canvas = cv2.drawContours(canvas, contours, -1, (0, 255, 0), 2)
    msg = f"Found {info['total_contours']} contours, returned {info['returned_contours']}. INFO: {json.dumps(info)}"
    return canvas, msg

def _draw_line(cv_img, params: Dict):
    """
    Draws a line segment between two points.
    Parameters:
        x1, y1: Start point coordinates
        x2, y2: End point coordinates
        color: Optional BGR list/tuple (default: [0, 255, 0])
        thickness: Line thickness (default: 2)
    """
    try:
        x1 = int(params.get("x1"))
        y1 = int(params.get("y1"))
        x2 = int(params.get("x2"))
        y2 = int(params.get("y2"))
    except (TypeError, ValueError):
        raise ValueError("x1, y1, x2, y2 must be valid integers.")

    color = _parse_bgr_color(params.get("color", (0, 255, 0)), (0, 255, 0))
    try:
        thickness = int(params.get("thickness", 2))
    except (TypeError, ValueError):
        thickness = 2
    thickness = max(1, thickness)

    canvas = cv_img.copy()
    cv2.line(canvas, (x1, y1), (x2, y2), color, thickness)
    
    info = {
        "start": [x1, y1],
        "end": [x2, y2],
        "color": list(color),
        "thickness": thickness
    }
    return canvas, f"Drew line from ({x1}, {y1}) to ({x2}, {y2}). INFO: {json.dumps(info)}"

def _contour_area(cv_img, params: Dict):
    """
    Calculates contour areas using cv2.contourArea and overlays the values.
    Shares selection parameters with _contours.
    """
    contours, selected, info = _find_and_rank_contours(cv_img, params)
    color = _parse_bgr_color(params.get("color", (255, 0, 0)), (255, 0, 0))
    try:
        thickness = int(params.get("thickness", 2))
    except (TypeError, ValueError):
        thickness = 2
    thickness = max(1, thickness)

    canvas = cv_img.copy()
    areas = []
    for rec in selected:
        area = float(rec["area"])
        areas.append({"index": rec["index"], "area": area, "bbox": rec["bbox"]})
        if rec["contour"] is not None:
            cv2.drawContours(canvas, [rec["contour"]], -1, color, thickness)
        bbox = rec["bbox"]
        label_pos = (int(bbox["x"]), max(0, int(bbox["y"] - 5)))
        cv2.putText(canvas, f"{area:.1f}", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    info["areas"] = areas
    info["measurement"] = "contour_area"
    msg = f"Calculated contour areas with cv2.contourArea. INFO: {json.dumps(info)}"
    return canvas, msg

def _arc_length(cv_img, params: Dict):
    """
    Computes contour perimeters using cv2.arcLength and overlays the values.
    Shares selection parameters with _contours.
    """
    contours, selected, info = _find_and_rank_contours(cv_img, params)
    color = _parse_bgr_color(params.get("color", (0, 0, 255)), (0, 0, 255))
    try:
        thickness = int(params.get("thickness", 2))
    except (TypeError, ValueError):
        thickness = 2
    thickness = max(1, thickness)

    canvas = cv_img.copy()
    perimeters = []
    for rec in selected:
        perimeter = float(cv2.arcLength(rec["contour"], True))
        perimeters.append({"index": rec["index"], "perimeter": perimeter, "bbox": rec["bbox"]})
        if rec["contour"] is not None:
            cv2.drawContours(canvas, [rec["contour"]], -1, color, thickness)
        bbox = rec["bbox"]
        cx = int(bbox["x"] + bbox["width"] / 2)
        cy = int(bbox["y"] + bbox["height"] / 2)
        cv2.putText(canvas, f"{perimeter:.1f}", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    info["perimeters"] = perimeters
    info["measurement"] = "arc_length"
    msg = f"Computed contour perimeters with cv2.arcLength. INFO: {json.dumps(info)}"
    return canvas, msg

def _approx_poly(cv_img, params: Dict):
    """
    Approximates contours using cv2.approxPolyDP for simplified polygon representation.
    Parameters:
        epsilon_ratio: fraction of contour perimeter to use for approximation (default: 0.02)
        color/thickness and contour selection parameters mirror _contours
    """
    contours, selected, info = _find_and_rank_contours(cv_img, params)
    try:
        epsilon_ratio = float(params.get("epsilon_ratio", 0.02))
    except (TypeError, ValueError):
        epsilon_ratio = 0.02
    epsilon_ratio = max(0.0, epsilon_ratio)

    color = _parse_bgr_color(params.get("color", (255, 0, 255)), (255, 0, 255))
    try:
        thickness = int(params.get("thickness", 2))
    except (TypeError, ValueError):
        thickness = 2
    thickness = max(1, thickness)

    canvas = cv_img.copy()
    approx_info = []
    for rec in selected:
        peri = cv2.arcLength(rec["contour"], True)
        epsilon = epsilon_ratio * peri
        approx = cv2.approxPolyDP(rec["contour"], epsilon, True)
        if approx is not None and approx.size > 0:
            cv2.drawContours(canvas, [approx], -1, color, thickness)
            centroid = np.mean(approx.reshape(-1, 2), axis=0)
            label_pos = (int(centroid[0]), int(centroid[1]))
            cv2.putText(canvas, f"{len(approx)}pts", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            approx_points = approx.reshape(-1, 2).astype(int).tolist()
        else:
            approx_points = []
        approx_info.append(
            {
                "index": rec["index"],
                "points_count": len(approx_points),
                "points": approx_points,
                "bbox": rec["bbox"],
                "epsilon": float(epsilon)
            }
        )

    info["approx"] = approx_info
    info["epsilon_ratio"] = float(epsilon_ratio)
    info["measurement"] = "approx_poly_dp"
    msg = f"Approximated contours with cv2.approxPolyDP. INFO: {json.dumps(info)}"
    return canvas, msg

def _histogram(cv_img, mode: str, params: Dict = None):
    """
    Apply histogram equalization or CLAHE to an image.
    
    Args:
        cv_img: Input image (BGR format)
        mode: "equalize" or "clahe"
        params: Optional dictionary with:
            - "color_mode": "grayscale" (default), "bgr" (process each channel), or "hsv" (process V channel)
            - "channels": List of channel indices to process (e.g., [0, 1, 2] for all BGR channels)
                         Only used when color_mode is "bgr"
            - "clip_limit": CLAHE clip limit (default: 2.0)
            - "tile_grid_size": CLAHE tile grid size (default: (8, 8))
    
    Returns:
        Tuple of (processed_image, message)
    """
    if params is None:
        params = {}
    
    mode = mode.lower()
    color_mode = params.get("color_mode", "grayscale").lower()
    
    if mode not in ["equalize", "clahe"]:
        raise ValueError("histogram mode must be 'equalize' or 'clahe'.")
    
    # CLAHE parameters
    clip_limit = params.get("clip_limit", 2.0)
    tile_grid_size = tuple(params.get("tile_grid_size", [8, 8]))
    
    if mode == "equalize":
        if color_mode == "grayscale":
            # Convert to grayscale and apply histogram equalization
            gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
            eq = cv2.equalizeHist(gray)
            result = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
            msg = "Applied histogram equalization (grayscale mode)."
        
        elif color_mode == "bgr":
            # Apply histogram equalization to each BGR channel separately
            channels = params.get("channels", [0, 1, 2])
            result = cv_img.copy()
            for ch in channels:
                if 0 <= ch < 3:
                    result[:, :, ch] = cv2.equalizeHist(cv_img[:, :, ch])
            msg = f"Applied histogram equalization to BGR channels {channels}."
        
        elif color_mode == "hsv":
            # Convert to HSV and apply histogram equalization to V channel only
            hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
            result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            msg = "Applied histogram equalization to HSV V channel."
        
        else:
            raise ValueError("color_mode must be 'grayscale', 'bgr', or 'hsv'.")
    
    elif mode == "clahe":
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        
        if color_mode == "grayscale":
            # Convert to grayscale and apply CLAHE
            gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
            cl = clahe.apply(gray)
            result = cv2.cvtColor(cl, cv2.COLOR_GRAY2BGR)
            msg = f"Applied CLAHE (grayscale mode, clipLimit={clip_limit}, tileGridSize={tile_grid_size})."
        
        elif color_mode == "bgr":
            # Apply CLAHE to each BGR channel separately
            channels = params.get("channels", [0, 1, 2])
            result = cv_img.copy()
            for ch in channels:
                if 0 <= ch < 3:
                    result[:, :, ch] = clahe.apply(cv_img[:, :, ch])
            msg = f"Applied CLAHE to BGR channels {channels} (clipLimit={clip_limit}, tileGridSize={tile_grid_size})."
        
        elif color_mode == "hsv":
            # Convert to HSV and apply CLAHE to V channel only
            hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
            result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            msg = f"Applied CLAHE to HSV V channel (clipLimit={clip_limit}, tileGridSize={tile_grid_size})."
        
        else:
            raise ValueError("color_mode must be 'grayscale', 'bgr', or 'hsv'.")
    
    return result, msg

def _dft_magnitude(cv_img):
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude = 20 * np.log(cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1]) + 1e-5)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    mag_uint8 = magnitude.astype(np.uint8)
    return cv2.cvtColor(mag_uint8, cv2.COLOR_GRAY2BGR), "Computed DFT magnitude spectrum."

def _template_match(cv_img, params: Dict):
    template_path = params.get("template_path")
    method = str(params.get("method", "ccorr")).lower()
    methods = {
        "sqdiff": cv2.TM_SQDIFF,
        "ccorr": cv2.TM_CCORR_NORMED,
        "ccoeff": cv2.TM_CCOEFF_NORMED,
    }
    if method not in methods:
        raise ValueError("template match method must be sqdiff, ccorr, or ccoeff.")
    if not template_path:
        raise ValueError("template_path is required for template_match.")

    tmpl = load_image(template_path)
    tmpl = cv2.cvtColor(np.array(tmpl), cv2.COLOR_RGB2BGR)
    res = cv2.matchTemplate(cv_img, tmpl, methods[method])
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    top_left = min_loc if method == "sqdiff" else max_loc
    h, w = tmpl.shape[:2]
    bottom_right = (top_left[0] + w, top_left[1] + h)
    canvas = cv_img.copy()
    cv2.rectangle(canvas, top_left, bottom_right, (0, 0, 255), 2)
    score = min_val if method == "sqdiff" else max_val
    info = {
        "method": method,
        "score": float(score),
        "bbox": {
            'x':int(top_left[0]),
            'y':int(top_left[1]),
            'width':int(w),
            'height':int(h)
        },
        "top_left": {
            'x':int(top_left[0]),
            'y':int(top_left[1])
        },
        "bottom_right": {
            'x':int(bottom_right[0]),
            'y':int(bottom_right[1])
        },
        "template_size": {
            'width':int(w),
            'height':int(h)
        }
    }
    msg = f"Template match ({method}) score {score:.3f}. INFO: {json.dumps(info)}"
    return canvas, msg

def _hough_lines(cv_img, params: Dict = None):
    """
    Detects line segments using Hough transform with configurable parameters.
    Parameters:
        threshold: Accumulator threshold (default: 80, higher = stricter, fewer lines)
        minLineLength: Minimum line length (default: 50, higher = longer lines only)
        maxLineGap: Maximum gap between line segments (default: 10)
        canny_low: Canny edge detection low threshold (default: 80)
        canny_high: Canny edge detection high threshold (default: 200)
        max_lines: Maximum number of lines to return (default: 20)
    """
    if params is None:
        params = {}
    
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    
    # Get Canny parameters
    canny_low = int(params.get("canny_low", 80))
    canny_high = int(params.get("canny_high", 200))
    edges = cv2.Canny(gray, canny_low, canny_high)
    
    # Get HoughLinesP parameters with stricter defaults
    threshold = int(params.get("threshold", 80))  # Increased from 60 to 80
    minLineLength = int(params.get("minLineLength", 50))  # Increased from 30 to 50
    maxLineGap = int(params.get("maxLineGap", 10))
    
    # Validate parameters
    if threshold <= 0:
        raise ValueError("threshold must be positive.")
    if minLineLength <= 0:
        raise ValueError("minLineLength must be positive.")
    if maxLineGap < 0:
        raise ValueError("maxLineGap must be non-negative.")
    
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=threshold, 
                           minLineLength=minLineLength, maxLineGap=maxLineGap)
    canvas = cv_img.copy()
    lines_info = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = float(np.hypot(x2 - x1, y2 - y1))
            lines_info.append({
                "p1": {
                    'x': int(x1),
                    'y': int(y1)
                },
                "p2": {
                    'x': int(x2),
                    'y': int(y2)
                },
                "length": length
            })
            cv2.line(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
    
    lines_info.sort(key=lambda x: x["length"], reverse=True)
    
    # Limit number of returned lines
    max_lines = int(params.get("max_lines", 20))
    if max_lines > 0 and len(lines_info) > max_lines:
        selected = lines_info[:max_lines]
    else:
        selected = lines_info
    
    info = {
        "total_lines": len(lines_info),
        "returned_lines": len(selected),
        "lines": selected,
        "parameters": {
            "threshold": threshold,
            "minLineLength": minLineLength,
            "maxLineGap": maxLineGap,
            "canny_low": canny_low,
            "canny_high": canny_high
        }
    }
    msg = f"Detected {len(lines_info)} line segments, returned {len(selected)} (threshold={threshold}, minLineLength={minLineLength}). INFO: {json.dumps(info)}"
    return canvas, msg

def _hough_circles(cv_img, params: Dict = None):
    """
    Detects circles using Hough transform with configurable parameters.
    Parameters:
        dp: Inverse ratio of accumulator resolution (default: 1.2)
        minDist: Minimum distance between circle centers (default: 50, higher = fewer circles)
        param1: Upper threshold for edge detection (default: 100)
        param2: Accumulator threshold for center detection (default: 50, higher = stricter, fewer circles)
        minRadius: Minimum circle radius (default: 10)
        maxRadius: Maximum circle radius (default: 0 = no limit)
        max_circles: Maximum number of circles to return (default: 20)
    """
    if params is None:
        params = {}
    
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    
    # Get parameters with stricter defaults to reduce false positives
    dp = float(params.get("dp", 1.2))
    minDist = int(params.get("minDist", 50))  # Increased from 30 to 50
    param1 = int(params.get("param1", 100))
    param2 = int(params.get("param2", 50))  # Increased from 30 to 50 for stricter detection
    minRadius = int(params.get("minRadius", 10))
    maxRadius = int(params.get("maxRadius", 0))  # 0 means no limit
    
    # Validate parameters
    if dp <= 0:
        raise ValueError("dp must be positive.")
    if minDist <= 0:
        raise ValueError("minDist must be positive.")
    if param1 <= 0:
        raise ValueError("param1 must be positive.")
    if param2 <= 0:
        raise ValueError("param2 must be positive.")
    if minRadius < 0:
        raise ValueError("minRadius must be non-negative.")
    if maxRadius < 0:
        raise ValueError("maxRadius must be non-negative.")
    if maxRadius > 0 and maxRadius < minRadius:
        raise ValueError("maxRadius must be >= minRadius.")
    
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=dp, minDist=minDist, 
                               param1=param1, param2=param2, minRadius=minRadius, maxRadius=maxRadius)
    canvas = cv_img.copy()
    circles_info = []
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for c in circles[0, :]:
            circles_info.append({
                "center": {
                    'x': int(c[0]),
                    'y': int(c[1])
                },
                "radius": int(c[2])
            })
            cv2.circle(canvas, (c[0], c[1]), c[2], (0, 255, 0), 2)
            cv2.circle(canvas, (c[0], c[1]), 2, (255, 0, 0), 3)
    
    circles_info.sort(key=lambda x: x["radius"], reverse=True)
    
    # Limit number of returned circles
    max_circles = int(params.get("max_circles", 20))
    if max_circles > 0 and len(circles_info) > max_circles:
        circles_info = circles_info[:max_circles]
    
    info = {
        "total_circles": len(circles_info),
        "circles": circles_info,
        "parameters": {
            "dp": dp,
            "minDist": minDist,
            "param1": param1,
            "param2": param2,
            "minRadius": minRadius,
            "maxRadius": maxRadius if maxRadius > 0 else None
        }
    }
    msg = f"Detected {len(circles_info)} circles (param2={param2}, minDist={minDist}). INFO: {json.dumps(info)}"
    return canvas, msg

def _watershed(cv_img, params: Dict = None):
    """
    Marker-based watershed if `_markers_path` was supplied by the dispatcher
    (via `markers_image_index`); otherwise falls back to the legacy auto-marker
    pipeline driven by `max_regions`.

    The marker branch reports `num_regions` only (compact response); the legacy
    branch keeps the original `total_regions` / `returned_regions` / `labels`
    contract for byte-equivalent behavior with pre-refactor call sites.
    """
    if params is None:
        params = {}

    markers_path = params.get("_markers_path")
    if markers_path is not None:
        if cv_img.ndim != 3 or cv_img.shape[2] != 3 or cv_img.dtype != np.uint8:
            raise ValueError(
                f"[watershed] topology image must be 8-bit BGR 3-channel, "
                f"got dtype={cv_img.dtype} shape={cv_img.shape}."
            )
        markers, load_warning = _load_markers_png(Path(markers_path))
        if markers.shape[:2] != cv_img.shape[:2]:
            raise ValueError(
                f"[watershed] markers shape {markers.shape[:2]} != image shape "
                f"{cv_img.shape[:2]}."
            )
        if np.any(markers < 0):
            raise ValueError(
                "[watershed] markers sidecar contains negative labels; "
                "expected non-negative seed labels (0=unknown, 1=background, "
                ">=2=seeds)."
            )
        labels = markers.copy().astype(np.int32)
        cv2.watershed(cv_img.copy(), labels)
        unique_labels = sorted(int(l) for l in np.unique(labels))
        region_labels = [l for l in unique_labels if l not in (-1, 1)]
        vis = _colorize_watershed(cv_img, labels)
        info: Dict[str, Any] = {
            "mode": "marker_based",
            "num_regions": len(region_labels),
            "markers_source": str(markers_path),
        }
        if load_warning:
            info["markers_load_warning"] = load_warning
        msg = (
            f"Applied marker-based watershed. Found {len(region_labels)} regions. "
            f"INFO: {json.dumps(info)}"
        )
        return vis, msg

    # ===== Legacy auto-marker branch -- runtime-behavior-equivalent to original =====
    img = cv_img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    cv2.watershed(img, markers)
    img[markers == -1] = [255, 0, 0]
    labels = markers.copy()
    unique_labels = np.unique(labels)
    # exclude border (-1) and background (1)
    region_labels = [int(l) for l in unique_labels if l not in (-1, 1)]

    max_regions = int(params.get("max_regions", 20))
    if max_regions > 0 and len(region_labels) > max_regions:
        returned_labels = region_labels[:max_regions]
    else:
        returned_labels = region_labels

    info = {
        "total_regions": len(region_labels),
        "returned_regions": len(returned_labels),
        "labels": returned_labels
    }
    msg = f"Applied watershed segmentation. Found {len(region_labels)} regions, returned {len(returned_labels)}. INFO: {json.dumps(info)}"
    return img, msg

def _compute_peaks_and_markers(
    mask: np.ndarray,
    params: Dict[str, Any],
) -> Tuple[List[Tuple[int, int]], np.ndarray, Dict[str, Any]]:
    """Pure algorithm: 8U binary mask -> (peaks_yx, markers_uint16, info).

    No file IO. Caller is responsible for mask loading / shape sanity / drawing.
    Implements: cv2.distanceTransform(float32) -> dilate==dist local-max ->
    cv2.connectedComponents to collapse plateau -> threshold (max of rel/abs)
    -> exclude_border -> max_peaks truncation -> 16U markers construction.
    """
    min_distance = int(params.get("min_distance", 5))
    threshold_rel = float(params.get("threshold_rel", 0.4))
    threshold_abs_raw = params.get("threshold_abs", None)
    exclude_border = int(params.get("exclude_border", 0))
    max_peaks_raw = params.get("max_peaks", None)
    if min_distance < 1:
        raise ValueError(f"[peak_local_max] min_distance must be >= 1, got {min_distance}.")
    if not (0.0 <= threshold_rel <= 1.0):
        raise ValueError(f"[peak_local_max] threshold_rel must be in [0, 1], got {threshold_rel}.")
    if exclude_border < 0:
        raise ValueError(f"[peak_local_max] exclude_border must be >= 0, got {exclude_border}.")
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError(
            f"[peak_local_max] mask must be 2-D uint8, got dtype={mask.dtype} shape={mask.shape}."
        )

    if np.count_nonzero(mask) == 0:
        # degenerate: no foreground; emit valid markers with background label=1 only.
        markers = np.zeros(mask.shape, dtype=np.uint16)
        markers[mask == 0] = 1
        info: Dict[str, Any] = {
            "num_peaks": 0, "max_label": 1,
            "min_distance": min_distance, "threshold_rel": threshold_rel,
            "warning": "no foreground pixel in mask; markers contain only background label=1.",
        }
        return [], markers, info
    if (mask > 0).all():
        # cv2.watershed requires at least one background pixel.
        raise ValueError(
            "[peak_local_max] mask contains no background pixels; "
            "cv2.watershed is undefined without a background label."
        )

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)  # float32

    # ---- Local-max + plateau collapse (C2 must-fix) ----
    k = 2 * int(min_distance) + 1
    dilated = cv2.dilate(dist, np.ones((k, k), np.uint8))
    peak_mask = ((dilated == dist) & (dist > 0)).astype(np.uint8)

    thr_rel = float(threshold_rel) * float(dist.max())
    if threshold_abs_raw is not None:
        thr = max(thr_rel, float(threshold_abs_raw))
    else:
        thr = thr_rel
    peak_mask[dist < thr] = 0

    if exclude_border > 0:
        eb = int(exclude_border)
        peak_mask[:eb, :] = 0
        peak_mask[-eb:, :] = 0
        peak_mask[:, :eb] = 0
        peak_mask[:, -eb:] = 0

    n_blobs, blob_labels = cv2.connectedComponents(peak_mask, connectivity=8)
    peaks_yx: List[Tuple[int, int]] = []
    for b in range(1, n_blobs):
        ys, xs = np.where(blob_labels == b)
        if ys.size == 0:
            continue
        i = int(np.argmax(dist[ys, xs]))
        peaks_yx.append((int(ys[i]), int(xs[i])))

    if max_peaks_raw is not None:
        max_peaks = int(max_peaks_raw)
        if max_peaks <= 0:
            raise ValueError(
                f"[peak_local_max] max_peaks must be a positive integer or null, got {max_peaks}."
            )
        if len(peaks_yx) > max_peaks:
            peaks_yx.sort(key=lambda p: -float(dist[p[0], p[1]]))
            peaks_yx = peaks_yx[:max_peaks]

    if len(peaks_yx) > 65533:
        raise ValueError(
            f"[peak_local_max] too many peaks ({len(peaks_yx)}); 16U markers PNG "
            f"cap is 65534 seeds (labels 2..65535). Tighten threshold_rel or set max_peaks."
        )

    # ---- Build markers ----
    markers = np.zeros(mask.shape, dtype=np.uint16)
    markers[mask == 0] = 1
    for i, (y, x) in enumerate(peaks_yx, start=2):
        markers[y, x] = i

    info = {
        "num_peaks": len(peaks_yx),
        "max_label": len(peaks_yx) + 1,
        "min_distance": min_distance,
        "threshold_rel": threshold_rel,
        "threshold_abs": None if threshold_abs_raw is None else float(threshold_abs_raw),
        "exclude_border": int(exclude_border),
        "max_peaks": None if max_peaks_raw is None else int(max_peaks_raw),
        "viz_hint": (
            "Main output is a viz overlay; markers are in the sidecar 16U PNG "
            "and consumed by watershed via markers_image_index."
        ),
    }
    if len(peaks_yx) == 0:
        info["warning"] = "no peaks found; check threshold_rel / mask_image_index."

    return peaks_yx, markers, info


def _peak_local_max(
    main_path: Path,
    mask_path: Path,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], Dict[str, Any]]:
    """IO-aware facade over _compute_peaks_and_markers.

    Loads the mask (binary 0/255), loads the distance-viz only for shape
    sanity, then runs the pure algorithm. Returns (mask_uint8, markers_uint16,
    peaks_yx, info). The caller (`tool_peak_local_max`) drives the savers:
      - main viz: _make_viz_for_peaks(mask, peaks_yx) -> _save_cv_image
      - sidecar : _save_markers_png(markers, sidecar_path)
    """
    mask_bgr = _load_cv_bgr(mask_path)
    mask_gray = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2GRAY)
    mask = (mask_gray > 0).astype(np.uint8) * 255

    dist_viz_bgr = _load_cv_bgr(main_path)
    if dist_viz_bgr.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"[peak_local_max] mask shape {mask.shape[:2]} != distance image "
            f"shape {dist_viz_bgr.shape[:2]}; pass the distance_transform "
            f"output of the same mask to image_index."
        )

    peaks_yx, markers, info = _compute_peaks_and_markers(mask, params)
    return mask, markers, peaks_yx, info


def _grabcut(cv_img, params: Dict):
    mode = str(params.get("preset", "center")).lower()
    h, w = cv_img.shape[:2]
    presets = {
        "center": (int(w * 0.1), int(h * 0.1), int(w * 0.8), int(h * 0.8)),
        "tight": (int(w * 0.2), int(h * 0.2), int(w * 0.6), int(h * 0.6)),
        "loose": (int(w * 0.05), int(h * 0.05), int(w * 0.9), int(h * 0.9)),
    }
    if mode not in presets:
        raise ValueError("grabcut preset must be center, tight, or loose.")
    rect = presets[mode]
    mask = np.zeros(cv_img.shape[:2], np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(cv_img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
    res = cv_img * mask2[:, :, np.newaxis]
    fg_pixels = int(mask2.sum())
    ratio = fg_pixels / (h * w) if h * w else 0
    info = {
        "preset": mode,
        "rect": [int(v) for v in rect],
        "foreground_pixels": fg_pixels,
        "foreground_ratio": float(ratio)
    }
    msg = f"Applied GrabCut with {mode} rectangle. INFO: {json.dumps(info)}"
    return res, msg

def _features(cv_img, method: str, params: Dict = None):
    method = method.lower()
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    canvas = cv_img.copy()
    message = ""

    if method == "harris":
        gray_f = np.float32(gray)
        dst = cv2.cornerHarris(gray_f, 2, 3, 0.04)
        dst = cv2.dilate(dst, None)
        threshold = 0.01 * dst.max()
        corners = np.argwhere(dst > threshold)
        
        try:
            max_points = int(params.get("max_points", 50)) if params and isinstance(params, dict) else 50
        except Exception:
            max_points = 50
        
        # Sort by corner strength and limit
        corner_strengths = [(dst[y, x], (x, y)) for y, x in corners]
        corner_strengths.sort(reverse=True)
        selected_corners = corner_strengths[:max_points] if len(corner_strengths) > max_points else corner_strengths
        
        corner_list = []
        for strength, (x, y) in selected_corners:
            cv2.circle(canvas, (x, y), 3, (0, 0, 255), -1)
            corner_list.append([int(x), int(y)])
        
        message = f"Harris corners: {len(corners)} detected, returned {len(corner_list)}. Points: {json.dumps(corner_list)}"
    elif method == "shi_tomasi":
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=200, qualityLevel=0.01, minDistance=5)
        corners = corners.astype(np.intp) if corners is not None else []
        try:
            max_points = int(params.get("max_points", 50)) if params and isinstance(params, dict) else 50
        except Exception:
            max_points = 50
        corner_list = []
        for c in corners[:max_points]:
            x, y = c.ravel()
            cv2.circle(canvas, (x, y), 3, (0, 255, 0), -1)
            corner_list.append([int(x), int(y)])
        message = f"Shi-Tomasi corners: {len(corners)}. Returned {len(corner_list)} points: {json.dumps(corner_list)}"
    elif method == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise ValueError("SIFT not available in this OpenCV build.")
        sift = cv2.SIFT_create()
        kps, _ = sift.detectAndCompute(gray, None)
        canvas = cv2.drawKeypoints(cv_img, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        try:
            max_points = int(params.get("max_points", 50)) if params and isinstance(params, dict) else 50
        except Exception:
            max_points = 50
        coords = [[int(k.pt[0]), int(k.pt[1])] for k in kps[:max_points]]
        message = f"SIFT keypoints: {len(kps)}. Returned {len(coords)} points: {json.dumps(coords)}"
    elif method == "surf":
        if not hasattr(cv2, "xfeatures2d") or not hasattr(cv2.xfeatures2d, "SURF_create"):
            raise ValueError("SURF requires xfeatures2d (contrib) build.")
        surf = cv2.xfeatures2d.SURF_create()
        kps, _ = surf.detectAndCompute(gray, None)
        canvas = cv2.drawKeypoints(cv_img, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        try:
            max_points = int(params.get("max_points", 50)) if params and isinstance(params, dict) else 50
        except Exception:
            max_points = 50
        coords = [[int(k.pt[0]), int(k.pt[1])] for k in kps[:max_points]]
        message = f"SURF keypoints: {len(kps)}. Returned {len(coords)} points: {json.dumps(coords)}"
    elif method == "fast":
        fast = cv2.FastFeatureDetector_create()
        kps = fast.detect(gray, None)
        canvas = cv2.drawKeypoints(cv_img, kps, None, color=(255, 0, 0))
        try:
            max_points = int(params.get("max_points", 50)) if params and isinstance(params, dict) else 50
        except Exception:
            max_points = 50
        coords = [[int(k.pt[0]), int(k.pt[1])] for k in kps[:max_points]]
        message = f"FAST keypoints: {len(kps)}. Returned {len(coords)} points: {json.dumps(coords)}"
    elif method == "brief":
        if not hasattr(cv2, "xfeatures2d") or not hasattr(cv2.xfeatures2d, "BriefDescriptorExtractor_create"):
            raise ValueError("BRIEF requires xfeatures2d (contrib) build.")
        fast = cv2.FastFeatureDetector_create()
        kps = fast.detect(gray, None)
        brief = cv2.xfeatures2d.BriefDescriptorExtractor_create()
        kps, _ = brief.compute(gray, kps)
        canvas = cv2.drawKeypoints(cv_img, kps, None, color=(0, 255, 0))
        try:
            max_points = int(params.get("max_points", 50)) if params and isinstance(params, dict) else 50
        except Exception:
            max_points = 50
        coords = [[int(k.pt[0]), int(k.pt[1])] for k in kps[:max_points]]
        message = f"BRIEF keypoints: {len(kps)}. Returned {len(coords)} points: {json.dumps(coords)}"
    elif method == "orb":
        orb = cv2.ORB_create()
        kps, _ = orb.detectAndCompute(gray, None)
        canvas = cv2.drawKeypoints(cv_img, kps, None, color=(0, 255, 0), flags=0)
        try:
            max_points = int(params.get("max_points", 50)) if params and isinstance(params, dict) else 50
        except Exception:
            max_points = 50
        coords = [[int(k.pt[0]), int(k.pt[1])] for k in kps[:max_points]]
        message = f"ORB keypoints: {len(kps)}. Returned {len(coords)} points: {json.dumps(coords)}"
    else:
        raise ValueError("feature method must be one of: harris, shi_tomasi, sift, surf, fast, brief, orb.")
    return canvas, message

def _denoise(cv_img, params: Dict):
    """
    Fast non-local means denoising with optional custom parameters.
    
    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "mode": "fast_means_gray", "fast_means_color", or "fast_means_bgr_channel" (default: "fast_means_color")
            - "h": float for luminance (default: 10, range: 1-50)
            - "h_color": float for color (default: 10, range: 1-50)
            - "template_window": int, must be odd (default: 7, range: 3-21)
            - "search_window": int, must be odd (default: 21, range: 3-31)
            - "channels": list of channel indices for BGR channel mode (default: [0, 1, 2])
    
    Returns:
        Tuple of (denoised_image, message)
    """
    mode = str(params.get("mode", "fast_means_color")).lower()

    def _validate_window(val, default, name, low, high):
        try:
            v = int(val)
        except Exception:
            v = default
        if v < low or v > high:
            v = default
        if v % 2 == 0:
            v += 1  # ensure odd
        return v

    if mode == "fast_means_gray":
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        try:
            h = float(params.get("h", 10))
        except Exception:
            h = 10.0
        h = max(1.0, min(h, 50.0))
        template_window = _validate_window(params.get("template_window", 7), 7, "template_window", 3, 21)
        search_window = _validate_window(params.get("search_window", 21), 21, "search_window", 3, 31)
        dst = cv2.fastNlMeansDenoising(gray, None, h, template_window, search_window)
        info = {
            "mode": mode,
            "h": float(h),
            "template_window": int(template_window),
            "search_window": int(search_window),
        }
        return cv2.cvtColor(dst, cv2.COLOR_GRAY2BGR), f"Applied fastNlMeansDenoising (grayscale). INFO: {json.dumps(info)}"

    elif mode == "fast_means_color":
        try:
            h = float(params.get("h", 10))
        except Exception:
            h = 10.0
        try:
            h_color = float(params.get("h_color", 10))
        except Exception:
            h_color = 10.0
        h = max(1.0, min(h, 50.0))
        h_color = max(1.0, min(h_color, 50.0))
        template_window = _validate_window(params.get("template_window", 7), 7, "template_window", 3, 21)
        search_window = _validate_window(params.get("search_window", 21), 21, "search_window", 3, 31)
        dst = cv2.fastNlMeansDenoisingColored(cv_img, None, h, h_color, template_window, search_window)
        info = {
            "mode": mode,
            "h": float(h),
            "h_color": float(h_color),
            "template_window": int(template_window),
            "search_window": int(search_window),
        }
        return dst, f"Applied fastNlMeansDenoisingColored. INFO: {json.dumps(info)}"
    
    elif mode == "fast_means_bgr_channel":
        # Apply denoising to each BGR channel separately
        channels = params.get("channels", [0, 1, 2])
        try:
            h = float(params.get("h", 10))
        except Exception:
            h = 10.0
        h = max(1.0, min(h, 50.0))
        template_window = _validate_window(params.get("template_window", 7), 7, "template_window", 3, 21)
        search_window = _validate_window(params.get("search_window", 21), 21, "search_window", 3, 31)
        
        result = cv_img.copy()
        for ch in channels:
            if 0 <= ch < 3:
                result[:, :, ch] = cv2.fastNlMeansDenoising(cv_img[:, :, ch], None, h, template_window, search_window)
        
        info = {
            "mode": mode,
            "channels": channels,
            "h": float(h),
            "template_window": int(template_window),
            "search_window": int(search_window),
        }
        return result, f"Applied fastNlMeansDenoising to BGR channels {channels}. INFO: {json.dumps(info)}"

    else:
        raise ValueError("denoise mode must be fast_means_gray, fast_means_color, or fast_means_bgr_channel.")

def _inpaint(cv_img, params: Dict):
    """
    Inpaint (fill) regions in the image using automatically generated mask.
    
    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "preset": "canny" or "threshold" (default: "canny")
            - "canny_low": int for Canny low threshold (default: 100, range: 0-255)
            - "canny_high": int for Canny high threshold (default: 200, range: 0-255)
            - "threshold_value": int for threshold mode (default: 127, range: 0-255)
            - "radius": int for inpaint radius (default: 3, range: 1-10)
            - "method": "telea" or "ns" (default: "telea")
    
    Returns:
        Tuple of (inpainted_image, message)
    """
    strategy = str(params.get("preset", "canny")).lower()
    radius = int(params.get("radius", 3))
    radius = max(1, min(radius, 10))
    method = str(params.get("method", "telea")).lower()
    
    if method == "telea":
        inpaint_method = cv2.INPAINT_TELEA
    elif method == "ns":
        inpaint_method = cv2.INPAINT_NS
    else:
        raise ValueError("inpaint method must be 'telea' or 'ns'.")
    
    if strategy == "canny":
        canny_low = int(params.get("canny_low", 100))
        canny_high = int(params.get("canny_high", 200))
        canny_low = max(0, min(255, canny_low))
        canny_high = max(0, min(255, canny_high))
        if canny_low > canny_high:
            canny_low, canny_high = canny_high, canny_low
        
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, canny_low, canny_high)
        mask = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        msg_detail = f"Canny ({canny_low}, {canny_high})"
    
    elif strategy == "threshold":
        threshold_value = int(params.get("threshold_value", 127))
        threshold_value = max(0, min(255, threshold_value))
        
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
        msg_detail = f"threshold ({threshold_value})"
    
    else:
        raise ValueError("inpaint preset must be 'canny' or 'threshold'.")
    
    res = cv2.inpaint(cv_img, mask, radius, inpaint_method)
    info = {
        "preset": strategy,
        "mask_strategy": msg_detail,
        "radius": radius,
        "method": method
    }
    return res, f"Inpainted regions using {strategy} mask. INFO: {json.dumps(info)}"

def _inrange_color(cv_img, params: Dict):
    """
    Create a mask for pixels within a given color range.

    Args:
        cv_img: Input image (BGR format)
        params: Dictionary with:
            - "colorspace": "hsv" (default) or "bgr"
            - "lower": [h/b, s/g, v/r] - lower bound for color range
            - "upper": [h/b, s/g, v/r] - upper bound for color range
            - "output_format": "mask" (default) or "masked_image"
                - "mask": returns binary mask as a 3-channel image
                - "masked_image": returns original image with mask applied

    Returns:
        Tuple of (output_image, message)
    """
    colorspace = str(params.get("colorspace", "hsv")).lower()
    output_format = str(params.get("output_format", "mask")).lower()
    lower, upper = _parse_color_range(params, colorspace)

    if colorspace == "hsv":
        proc = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
    elif colorspace == "bgr":
        proc = cv_img.copy()
    else:
        raise ValueError("colorspace must be 'hsv' or 'bgr'.")

    mask = cv2.inRange(proc, lower, upper)
    count = int(np.count_nonzero(mask))
    ratio = count / mask.size if mask.size else 0

    # Prepare output based on format
    if output_format == "mask":
        # Return binary mask as 3-channel image
        result = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elif output_format == "masked_image":
        # Return original image with mask applied
        result = cv2.bitwise_and(cv_img, cv_img, mask=mask)
    else:
        raise ValueError("output_format must be 'mask' or 'masked_image'.")

    info = {
        "colorspace": colorspace,
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "output_format": output_format,
        "mask_pixels": count,
        "mask_ratio": float(ratio)
    }
    msg = f"Applied color range mask ({colorspace}). INFO: {json.dumps(info)}"
    return result, msg

def _distance_transform(cv_img, params: Optional[Dict] = None):
    """L1/L2/C distance transform with 8U normalized output for VLM viewing."""
    params = params or {}
    mask_threshold = int(params.get("mask_threshold", 0))
    distance_type_str = str(params.get("distance_type", "l2")).lower()
    mask_size = int(params.get("mask_size", 5))

    dtype_map = {
        "l2": cv2.DIST_L2,
        "l1": cv2.DIST_L1,
        "c":  cv2.DIST_C,
    }
    if distance_type_str not in dtype_map:
        raise ValueError(
            f"[distance_transform] distance_type must be one of {sorted(dtype_map)}, "
            f"got {distance_type_str!r}."
        )
    if mask_size not in (0, 3, 5):
        raise ValueError(
            f"[distance_transform] mask_size must be 0, 3, or 5; got {mask_size}."
        )
    # NOTE: Codex probe confirms OpenCV 4.13.0 accepts L1+5 (probe_distance_transform.py);
    # no special-case rejection for distance_type=="l1" and mask_size==5.

    # Accept 3-ch BGR (e.g. from inrange_color which always returns BGR) and
    # coerce to single-channel binary using a >threshold rule.
    if cv_img.ndim == 3:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv_img
    binary = (gray > mask_threshold).astype(np.uint8) * 255

    dist = cv2.distanceTransform(binary, dtype_map[distance_type_str], mask_size)
    max_distance = float(dist.max()) if dist.size else 0.0
    if max_distance > 0:
        viz = (dist / max_distance * 255.0).clip(0, 255).astype(np.uint8)
    else:
        viz = np.zeros_like(binary, dtype=np.uint8)

    viz_bgr = cv2.cvtColor(viz, cv2.COLOR_GRAY2BGR)
    info = {
        "distance_type": distance_type_str,
        "mask_size": int(mask_size),
        "mask_threshold": int(mask_threshold),
        "max_distance": float(max_distance),
        "foreground_pixels": int(np.count_nonzero(binary)),
    }
    msg = (
        f"Computed {distance_type_str.upper()} distance transform "
        f"(max={max_distance:.2f}). INFO: {json.dumps(info)}"
    )
    return viz_bgr, msg


def _crop(cv_img, params: Dict):
    """
    Crops a region from the image.
    Parameters:
        x: x-coordinate of top-left corner (default: 0)
        y: y-coordinate of top-left corner (default: 0)
        width: width of the crop region (required)
        height: height of the crop region (required)
    """
    h_orig, w_orig = cv_img.shape[:2]
    
    try:
        x = int(params.get("x", 0))
        y = int(params.get("y", 0))
        width = int(params.get("width", 0))
        height = int(params.get("height", 0))
    except (ValueError, TypeError):
        raise ValueError("crop parameters must be integers: x, y, width, height.")
    
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive integers, got width={width}, height={height}.")
    if x < 0 or y < 0:
        raise ValueError(f"x and y must be non-negative integers, got x={x}, y={y}.")
    if x + width > w_orig or y + height > h_orig:
        raise ValueError(f"Crop region exceeds image bounds. Image size: {w_orig}x{h_orig}, crop: x={x}, y={y}, width={width}, height={height}.")
    
    cropped = cv_img[y:y+height, x:x+width]
    
    info = {
        "original_size": [w_orig, h_orig],
        "crop_region": {"x": x, "y": y, "width": width, "height": height},
        "cropped_size": [width, height]
    }
    msg = f"Cropped region ({x}, {y}, {width}, {height}) from {w_orig}x{h_orig} image. INFO: {json.dumps(info)}"
    return cropped, msg

def _zoom_in(cv_img, params: Dict):
    """
    Zooms into a region of the image by cropping and optionally resizing.
    Parameters:
        x: x-coordinate of top-left corner (default: 0)
        y: y-coordinate of top-left corner (default: 0)
        width: width of the region to zoom (required)
        height: height of the region to zoom (required)
        scale: optional scale factor to enlarge the cropped region (default: 1.0, meaning keep original size)
        or target_width/target_height: optional target dimensions to resize the cropped region to
    """
    h_orig, w_orig = cv_img.shape[:2]
    
    try:
        x = int(params.get("x", 0))
        y = int(params.get("y", 0))
        width = int(params.get("width", 0))
        height = int(params.get("height", 0))
    except (ValueError, TypeError):
        raise ValueError("zoom_in parameters must be integers: x, y, width, height.")
    
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive integers, got width={width}, height={height}.")
    if x < 0 or y < 0:
        raise ValueError(f"x and y must be non-negative integers, got x={x}, y={y}.")
    if x + width > w_orig or y + height > h_orig:
        raise ValueError(f"Zoom region exceeds image bounds. Image size: {w_orig}x{h_orig}, zoom: x={x}, y={y}, width={width}, height={height}.")
    
    cropped = cv_img[y:y+height, x:x+width]
    
    target_width = None
    target_height = None
    scale = params.get("scale")
    
    if scale is not None:
        try:
            scale = float(scale)
            if scale <= 0 or scale > 10:
                raise ValueError(f"scale must be between 0 and 10, got {scale}.")
            target_width = int(width * scale)
            target_height = int(height * scale)
        except (ValueError, TypeError):
            raise ValueError(f"scale must be a positive number, got {scale}.")
    elif "target_width" in params or "target_height" in params:
        try:
            target_width = int(params.get("target_width", width))
            target_height = int(params.get("target_height", height))
            if target_width <= 0 or target_height <= 0:
                raise ValueError("target_width and target_height must be positive integers.")
            if target_width > 10000 or target_height > 10000:
                raise ValueError("target_width and target_height should not exceed 10000 pixels.")
        except (ValueError, TypeError):
            raise ValueError("target_width and target_height must be positive integers.")
    
    if target_width and target_height:
        zoomed = cv2.resize(cropped, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
        final_size = [target_width, target_height]
    else:
        zoomed = cropped
        final_size = [width, height]
    
    info = {
        "original_size": [w_orig, h_orig],
        "zoom_region": {"x": x, "y": y, "width": width, "height": height},
        "zoomed_size": final_size,
        "scale": scale if scale else None
    }
    msg = f"Zoomed into region ({x}, {y}, {width}, {height}) from {w_orig}x{h_orig} image, result size: {final_size[0]}x{final_size[1]}. INFO: {json.dumps(info)}"
    return zoomed, msg

def _floodFill(cv_img, params: Dict):
    """
    Performs flood fill operation starting from a seed point.
    Parameters:
        x: x-coordinate of seed point (required)
        y: y-coordinate of seed point (required)
        loDiff: lower difference/neighborhood connectivity (default: [10, 10, 10] for BGR)
        upDiff: upper difference/neighborhood connectivity (default: [10, 10, 10] for BGR)
        newVal: new fill color (default: [0, 255, 0] for green in BGR)
        flags: flood fill flags (default: 4 | cv2.FLOODFILL_FIXED_RANGE)
    """
    h_orig, w_orig = cv_img.shape[:2]
    
    try:
        x = int(params.get("x"))
        y = int(params.get("y"))
    except (ValueError, TypeError):
        raise ValueError("floodFill requires integer seed coordinates x and y.")
    
    # Validate seed point
    if x < 0 or x >= w_orig or y < 0 or y >= h_orig:
        raise ValueError(f"Seed point ({x}, {y}) is out of image bounds. Image size: {w_orig}x{h_orig}.")
    
    # Get optional parameters
    loDiff = params.get("loDiff", [10, 10, 10])
    upDiff = params.get("upDiff", [10, 10, 10])
    newVal = params.get("newVal", [0, 255, 0])  # Green in BGR
    
    # Convert to tuples if lists
    if isinstance(loDiff, list):
        loDiff = tuple(loDiff[:3]) if len(loDiff) >= 3 else (10, 10, 10)
    if isinstance(upDiff, list):
        upDiff = tuple(upDiff[:3]) if len(upDiff) >= 3 else (10, 10, 10)
    if isinstance(newVal, list):
        newVal = tuple(newVal[:3]) if len(newVal) >= 3 else (0, 255, 0)
    
    # Default flags: 4-connected, fixed range
    flags = params.get("flags", 4 | cv2.FLOODFILL_FIXED_RANGE)
    try:
        flags = int(flags)
    except (ValueError, TypeError):
        flags = 4 | cv2.FLOODFILL_FIXED_RANGE
    
    # Create a copy for flood fill
    img_copy = cv_img.copy()
    mask = np.zeros((h_orig + 2, w_orig + 2), np.uint8)
    
    # Perform flood fill
    retval, img_result, mask_result, rect = cv2.floodFill(
        img_copy, mask, (x, y), newVal, loDiff, upDiff, flags
    )
    
    # Count filled pixels
    filled_pixels = int(np.sum(mask_result[1:-1, 1:-1] > 0))
    total_pixels = h_orig * w_orig
    fill_ratio = float(filled_pixels) / total_pixels if total_pixels > 0 else 0
    
    info = {
        "seed_point": {"x": x, "y": y},
        "filled_pixels": filled_pixels,
        "fill_ratio": fill_ratio,
        "new_color": list(newVal) if isinstance(newVal, tuple) else newVal,
        "rect": {
            "x": int(rect[0]),
            "y": int(rect[1]),
            "width": int(rect[2]),
            "height": int(rect[3])
        } if rect else None
    }
    msg = f"Flood fill from seed point ({x}, {y}), filled {filled_pixels} pixels ({fill_ratio*100:.2f}%). INFO: {json.dumps(info)}"
    return img_result, msg

def _connectedComponentsWithStats(cv_img, params: Dict):
    """
    Finds connected components in a binary image and returns statistics.
    Parameters:
        threshold_mode: method to create binary image - "otsu", "binary", or "none" (default: "otsu")
        threshold_value: threshold value for binary mode (default: 127)
        connectivity: connectivity type - 4 or 8 (default: 8)
    """
    h_orig, w_orig = cv_img.shape[:2]
    
    # Convert to grayscale if needed
    if len(cv_img.shape) == 3:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv_img.copy()
    
    # Create binary image based on mode
    threshold_mode = str(params.get("threshold_mode", "otsu")).lower()
    connectivity = int(params.get("connectivity", 8))
    
    if threshold_mode == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif threshold_mode == "binary":
        threshold_value = int(params.get("threshold_value", 127))
        _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    elif threshold_mode == "none":
        binary = gray
    else:
        raise ValueError("threshold_mode must be one of: otsu, binary, none.")
    
    if connectivity not in [4, 8]:
        raise ValueError("connectivity must be 4 or 8.")
    
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    
    # Create visualization: draw bounding boxes and centroids
    canvas = cv_img.copy()
    components_info = []
    
    # Skip background (label 0)
    for i in range(1, num_labels):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        cx = float(centroids[i, 0])
        cy = float(centroids[i, 1])
        
        # Draw bounding box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # Draw centroid
        cv2.circle(canvas, (int(cx), int(cy)), 3, (0, 0, 255), -1)
        
        components_info.append({
            "label": i,
            "bbox": {
                "x": x,
                "y": y,
                "width": w,
                "height": h
            },
            "area": area,
            "centroid": {
                "x": cx,
                "y": cy
            }
        })
    
    # Sort by area (largest first)
    components_info.sort(key=lambda x: x["area"], reverse=True)
    
    # Limit number of returned components for readability
    max_components = int(params.get("max_components", 20))
    if max_components > 0:
        components_info = components_info[:max_components]
    
    info = {
        "total_components": num_labels - 1,  # Exclude background
        "returned_components": len(components_info),
        "connectivity": connectivity,
        "threshold_mode": threshold_mode,
        "components": components_info
    }
    msg = f"Found {num_labels - 1} connected components (connectivity={connectivity}). INFO: {json.dumps(info)}"
    return canvas, msg

def _convertScaleAbs(cv_img, params: Dict):
    """
    Converts image to absolute value and scales it to 0-255 range.
    This is useful for visualizing gradient images or other signed data.
    Parameters:
        alpha: optional scaling factor (default: 1.0)
        beta: optional offset (default: 0)
    """
    try:
        alpha = float(params.get("alpha", 1.0))
        beta = float(params.get("beta", 0))
    except (TypeError, ValueError):
        alpha = 1.0
        beta = 0
    
    # Ensure alpha is positive
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}.")
    
    # Convert to float for processing
    img_float = cv_img.astype(np.float32)
    
    # Apply scaling and offset
    scaled = cv2.convertScaleAbs(img_float * alpha + beta)
    
    info = {
        "alpha": float(alpha),
        "beta": float(beta),
        "output_range": [0, 255],
        "data_type": "uint8"
    }
    msg = f"Applied convertScaleAbs with alpha={alpha}, beta={beta}. INFO: {json.dumps(info)}"
    return scaled, msg

def _draw_circle(cv_img, params: Dict):
    """
    Draws a circle on the image.
    Parameters:
        x: x-coordinate of circle center (required)
        y: y-coordinate of circle center (required)
        radius: radius of the circle (required)
        color: optional BGR list/tuple (default: [0, 255, 0])
        thickness: line thickness, -1 for filled circle (default: 2)
    """
    h_orig, w_orig = cv_img.shape[:2]
    
    try:
        x = int(params.get("x"))
        y = int(params.get("y"))
        radius = int(params.get("radius"))
    except (TypeError, ValueError):
        raise ValueError("x, y, and radius must be valid integers.")
    
    # Validate circle parameters
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}.")
    if x < 0 or x >= w_orig or y < 0 or y >= h_orig:
        raise ValueError(f"Circle center ({x}, {y}) is out of image bounds. Image size: {w_orig}x{h_orig}.")
    
    color = _parse_bgr_color(params.get("color", (0, 255, 0)), (0, 255, 0))
    try:
        thickness = int(params.get("thickness", 2))
    except (TypeError, ValueError):
        thickness = 2
    
    canvas = cv_img.copy()
    cv2.circle(canvas, (x, y), radius, color, thickness)
    
    info = {
        "center": [x, y],
        "radius": radius,
        "color": list(color),
        "thickness": thickness,
        "filled": thickness == -1
    }
    return canvas, f"Drew circle at ({x}, {y}) with radius {radius}. INFO: {json.dumps(info)}"

def _draw_grid(cv_img, params: Dict):
    """
    Draws a regular grid by dividing the image into a specified number of rows and columns.
    Parameters:
        rows/cols: Number of row and column partitions
        color: Optional BGR list/tuple (default: [0, 255, 0])
        thickness: Line thickness (default: 1)
        show_border: Whether to draw the outer border (default: True)
        label_mode: "none", "grid_index", or "pixel" (default: "none")
        font_scale: Text scale for labels (default: 0.5)
    """
    try:
        rows = int(params.get("rows"))
        cols = int(params.get("cols"))
    except (TypeError, ValueError):
        raise ValueError("rows and cols must be valid integers.")
    if rows <= 0 or cols <= 0:
        raise ValueError(f"rows and cols must be positive integers, got rows={rows}, cols={cols}.")

    color = _parse_bgr_color(params.get("color", (0, 255, 0)), (0, 255, 0))
    try:
        thickness = int(params.get("thickness", 1))
    except (TypeError, ValueError):
        thickness = 1
    thickness = max(1, thickness)

    show_border = params.get("show_border", True)
    if isinstance(show_border, str):
        show_border = show_border.lower() not in {"false", "0", "no"}
    else:
        show_border = bool(show_border)

    label_mode = str(params.get("label_mode", "none")).lower()
    if label_mode not in {"none", "grid_index", "pixel"}:
        raise ValueError("label_mode must be one of: none, grid_index, pixel.")

    try:
        font_scale = float(params.get("font_scale", 0.5))
    except (TypeError, ValueError):
        font_scale = 0.5
    font_scale = max(0.1, font_scale)

    h, w = cv_img.shape[:2]
    row_edges = np.unique(np.round(np.linspace(0, h, rows + 1)).astype(int))
    col_edges = np.unique(np.round(np.linspace(0, w, cols + 1)).astype(int))

    canvas = cv_img.copy()

    x_positions = col_edges if show_border else col_edges[1:-1]
    y_positions = row_edges if show_border else row_edges[1:-1]

    for x in x_positions:
        x_draw = min(max(int(x), 0), max(w - 1, 0))
        cv2.line(canvas, (x_draw, 0), (x_draw, max(h - 1, 0)), color, thickness)
    for y in y_positions:
        y_draw = min(max(int(y), 0), max(h - 1, 0))
        cv2.line(canvas, (0, y_draw), (max(w - 1, 0), y_draw), color, thickness)

    if label_mode == "grid_index":
        for r in range(len(row_edges) - 1):
            y0, y1 = int(row_edges[r]), int(row_edges[r + 1])
            cy = int((y0 + y1) / 2)
            for c in range(len(col_edges) - 1):
                x0, x1 = int(col_edges[c]), int(col_edges[c + 1])
                cx = int((x0 + x1) / 2)
                cv2.putText(
                    canvas,
                    f"r{r}c{c}",
                    (max(0, cx - 16), max(12, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    color,
                    1,
                    cv2.LINE_AA,
                )
    elif label_mode == "pixel":
        for y in y_positions:
            y_draw = min(max(int(y), 0), max(h - 1, 0))
            for x in x_positions:
                x_draw = min(max(int(x), 0), max(w - 1, 0))
                text = f"({x_draw},{y_draw})"
                cv2.putText(
                    canvas,
                    text,
                    (min(max(0, x_draw + 2), max(w - 1, 0)), min(max(12, y_draw + 14), max(h - 1, 12))),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    info = {
        "rows": rows,
        "cols": cols,
        "image_size": [int(w), int(h)],
        "row_edges": row_edges.astype(int).tolist(),
        "col_edges": col_edges.astype(int).tolist(),
        "line_color": list(color),
        "thickness": thickness,
        "show_border": show_border,
        "label_mode": label_mode,
        "font_scale": float(font_scale),
    }
    msg = f"Drew a {rows}x{cols} grid overlay. INFO: {json.dumps(info)}"
    return canvas, msg

def _apply_op(cv_img, op_name: str, params: Dict):
    op_name = op_name.lower()
    if op_name == "colorspace_gray":
        return _colorspace(cv_img, "gray")
    if op_name == "colorspace_hsv":
        return _colorspace(cv_img, "hsv")
    if op_name == "colorspace_lab":
        return _colorspace(cv_img, "lab")
    if op_name == "resize":
        return _resize(cv_img, params)
    if op_name == "rotate":
        return _rotate(cv_img, params.get("angle", 0))
    if op_name == "translate":
        return _translate(cv_img, params)
    if op_name == "flip":
        return _flip(cv_img, params.get("direction", "horizontal"))
    if op_name == "autocontrast":
        return _autocontrast(cv_img, params)
    if op_name == "blur":
        return _blur(cv_img, params)
    if op_name == "sharpen":
        return _sharpen(cv_img, params)
    if op_name == "threshold":
        return _threshold(cv_img, params)
    if op_name == "morphology":
        return _morphology(cv_img, params)
    if op_name == "gradients":
        return _gradients(cv_img, params.get("mode", "sobel_x"))
    if op_name == "canny":
        return _canny(cv_img, params)
    if op_name == "pyramid":
        return _pyramid(cv_img, params.get("mode", "pyr_down"))
    if op_name == "contours":
        return _contours(cv_img, params)
    if op_name == "draw_line":
        return _draw_line(cv_img, params)
    if op_name == "contour_area":
        return _contour_area(cv_img, params)
    if op_name == "arc_length":
        return _arc_length(cv_img, params)
    if op_name == "approx_poly":
        return _approx_poly(cv_img, params)
    if op_name == "histogram":
        return _histogram(cv_img, params.get("mode", "equalize"), params)
    if op_name == "dft":
        return _dft_magnitude(cv_img)
    if op_name == "template_match":
        return _template_match(cv_img, params)
    if op_name == "hough_lines":
        return _hough_lines(cv_img, params)
    if op_name == "hough_circles":
        return _hough_circles(cv_img, params)
    if op_name == "watershed":
        return _watershed(cv_img, params)
    if op_name == "grabcut":
        return _grabcut(cv_img, params)
    if op_name == "features":
        return _features(cv_img, params.get("method", "orb"), params)
    if op_name == "denoise":
        return _denoise(cv_img, params)
    if op_name == "inpaint":
        return _inpaint(cv_img, params)
    if op_name == "inrange_color":
        return _inrange_color(cv_img, params)
    if op_name == "crop":
        return _crop(cv_img, params)
    if op_name == "zoom_in":
        return _zoom_in(cv_img, params)
    if op_name == "invert":
        return _invert(cv_img, params)
    if op_name == "floodfill":
        return _floodFill(cv_img, params)
    if op_name == "connected_components_with_stats":
        return _connectedComponentsWithStats(cv_img, params)
    if op_name == "convertscaleabs":
        return _convertScaleAbs(cv_img, params)
    if op_name == "draw_circle":
        return _draw_circle(cv_img, params)
    if op_name == "draw_grid":
        return _draw_grid(cv_img, params)
    if op_name == "distance_transform":
        return _distance_transform(cv_img, params)
    raise ValueError(f"Unsupported operation '{op_name}'.")



def _resolve_augmented_params(
    state: AtomicState,
    tool_name: str,
    image_index: int,
    param: Optional[Dict[str, Any]],
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> Dict[str, Any]:
    resolved = copy.deepcopy(param or {})

    if tool_name in {"crop", "zoom_in"}:
        missing = [k for k in ("x1", "y1", "x2", "y2") if k not in resolved]
        if missing:
            raise ValueError(
                f"{tool_name} requires absolute pixel coordinates "
                f"param.x1/param.y1/param.x2/param.y2; missing: {missing}."
            )
        try:
            x1 = int(resolved.pop("x1"))
            y1 = int(resolved.pop("y1"))
            x2 = int(resolved.pop("x2"))
            y2 = int(resolved.pop("y2"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{tool_name} requires param.x1/param.y1/param.x2/param.y2 to be integers."
            ) from exc
        if x1 < 0 or y1 < 0:
            raise ValueError(
                f"{tool_name} requires non-negative coordinates, got x1={x1}, y1={y1}."
            )
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"{tool_name} requires x2 > x1 and y2 > y1, got x1={x1}, y1={y1}, x2={x2}, y2={y2}."
            )
        if image_width is None or image_height is None:
            with _open(state.get_image(image_index)) as img:
                image_width, image_height = img.size
        if x2 > image_width or y2 > image_height:
            raise ValueError(
                f"{tool_name} region exceeds image bounds. "
                f"Image size: {image_width}x{image_height}, got x2={x2}, y2={y2}."
            )
        resolved["x"] = x1
        resolved["y"] = y1
        resolved["width"] = x2 - x1
        resolved["height"] = y2 - y1

    if tool_name == "template_match" and "template_image_index" in resolved:
        template_index = int(resolved.pop("template_image_index"))
        resolved["template_path"] = str(state.get_image(template_index))

    if tool_name == "watershed":
        if resolved.get("markers_image_index") is not None:
            markers_idx = int(resolved.pop("markers_image_index"))
            main_path = state.get_image(markers_idx)
            sidecar = main_path.with_suffix(".markers.png")
            if not sidecar.exists():
                raise ValueError(
                    f"[watershed] markers sidecar not found for image "
                    f"{markers_idx + 1}: {sidecar}"
                )
            resolved["_markers_path"] = str(sidecar)
        elif "markers_image_index" in resolved:
            # explicit None / null passed by user: clean up, do not propagate
            resolved.pop("markers_image_index")

    if tool_name == "peak_local_max":
        if resolved.get("mask_image_index") is not None:
            # Preserve a 1-based copy for the wrapper to surface in info["mask_image_index"]
            resolved["_mask_source_index"] = int(resolved["mask_image_index"]) + 1
            mask_idx = int(resolved.pop("mask_image_index"))
            resolved["_mask_path"] = str(state.get_image(mask_idx))
        elif "mask_image_index" in resolved:
            resolved.pop("mask_image_index")

    return resolved


def _execute_image_tool(
    state: AtomicState,
    tool_name: str,
    image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    _require_cv2()
    op_name = tool_name
    src_path = state.get_image(image_index)
    cv_img = _load_cv_bgr(src_path)
    resolved_param = _resolve_augmented_params(
        state,
        tool_name,
        image_index,
        param,
        image_width=cv_img.shape[1],
        image_height=cv_img.shape[0],
    )
    processed_img, message = _apply_op(cv_img, op_name, resolved_param)

    out_path = state.next_out()
    size = _save_cv_image(processed_img, out_path)
    new_index = state.add_image(out_path, label or f"{tool_name} from image {image_index + 1}")
    clean_message, info = _split_message_info(message)

    return {
        "ok": "true",
        "tool_name": tool_name,
        "op": op_name,
        "source_image_index": image_index + 1,
        "new_image_index": new_index + 1,
        "output_path": str(out_path),
        "label": label,
        "param": resolved_param,
        "message": clean_message,
        "info": info,
        "size": size,
    }

def tool_colorspace_gray(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute colorspace_gray."""
    return _execute_image_tool(state, "colorspace_gray", image_index=image_index, param=param, label=label)

def tool_colorspace_hsv(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute colorspace_hsv."""
    return _execute_image_tool(state, "colorspace_hsv", image_index=image_index, param=param, label=label)

def tool_colorspace_lab(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute colorspace_lab."""
    return _execute_image_tool(state, "colorspace_lab", image_index=image_index, param=param, label=label)

def tool_resize(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute resize."""
    return _execute_image_tool(state, "resize", image_index=image_index, param=param, label=label)

def tool_rotate(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute rotate."""
    return _execute_image_tool(state, "rotate", image_index=image_index, param=param, label=label)

def tool_translate(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute translate."""
    return _execute_image_tool(state, "translate", image_index=image_index, param=param, label=label)

def tool_flip(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute flip."""
    return _execute_image_tool(state, "flip", image_index=image_index, param=param, label=label)

def tool_autocontrast(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute autocontrast."""
    return _execute_image_tool(state, "autocontrast", image_index=image_index, param=param, label=label)

def tool_blur(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute blur."""
    return _execute_image_tool(state, "blur", image_index=image_index, param=param, label=label)

def tool_sharpen(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute sharpen."""
    return _execute_image_tool(state, "sharpen", image_index=image_index, param=param, label=label)

def tool_threshold(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute threshold."""
    return _execute_image_tool(state, "threshold", image_index=image_index, param=param, label=label)

def tool_morphology(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute morphology."""
    return _execute_image_tool(state, "morphology", image_index=image_index, param=param, label=label)

def tool_gradients(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute gradients."""
    return _execute_image_tool(state, "gradients", image_index=image_index, param=param, label=label)

def tool_canny(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute canny."""
    return _execute_image_tool(state, "canny", image_index=image_index, param=param, label=label)

def tool_pyramid(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute pyramid."""
    return _execute_image_tool(state, "pyramid", image_index=image_index, param=param, label=label)

def tool_contours(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute contours."""
    return _execute_image_tool(state, "contours", image_index=image_index, param=param, label=label)

def tool_draw_line(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute draw_line."""
    return _execute_image_tool(state, "draw_line", image_index=image_index, param=param, label=label)

def tool_contour_area(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute contour_area."""
    return _execute_image_tool(state, "contour_area", image_index=image_index, param=param, label=label)

def tool_arc_length(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute arc_length."""
    return _execute_image_tool(state, "arc_length", image_index=image_index, param=param, label=label)

def tool_approx_poly(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute approx_poly."""
    return _execute_image_tool(state, "approx_poly", image_index=image_index, param=param, label=label)

def tool_histogram(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute histogram."""
    return _execute_image_tool(state, "histogram", image_index=image_index, param=param, label=label)

def tool_dft(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute dft."""
    return _execute_image_tool(state, "dft", image_index=image_index, param=param, label=label)

def tool_template_match(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute template_match."""
    return _execute_image_tool(state, "template_match", image_index=image_index, param=param, label=label)

def tool_hough_lines(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute hough_lines."""
    return _execute_image_tool(state, "hough_lines", image_index=image_index, param=param, label=label)

def tool_hough_circles(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute hough_circles."""
    return _execute_image_tool(state, "hough_circles", image_index=image_index, param=param, label=label)

def tool_watershed(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute watershed."""
    return _execute_image_tool(state, "watershed", image_index=image_index, param=param, label=label)

def tool_grabcut(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute grabcut."""
    return _execute_image_tool(state, "grabcut", image_index=image_index, param=param, label=label)

def tool_features(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute features."""
    return _execute_image_tool(state, "features", image_index=image_index, param=param, label=label)

def tool_denoise(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute denoise."""
    return _execute_image_tool(state, "denoise", image_index=image_index, param=param, label=label)

def tool_inpaint(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute inpaint."""
    return _execute_image_tool(state, "inpaint", image_index=image_index, param=param, label=label)

def tool_inrange_color(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute inrange_color."""
    return _execute_image_tool(state, "inrange_color", image_index=image_index, param=param, label=label)

def tool_crop(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute crop."""
    return _execute_image_tool(state, "crop", image_index=image_index, param=param, label=label)

def tool_zoom_in(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute zoom_in."""
    return _execute_image_tool(state, "zoom_in", image_index=image_index, param=param, label=label)

def tool_invert(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute invert."""
    return _execute_image_tool(state, "invert", image_index=image_index, param=param, label=label)

def tool_floodfill(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute floodfill."""
    return _execute_image_tool(state, "floodfill", image_index=image_index, param=param, label=label)

def tool_connected_components_with_stats(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute connected_components_with_stats."""
    return _execute_image_tool(state, "connected_components_with_stats", image_index=image_index, param=param, label=label)

def tool_convertscaleabs(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute convertscaleabs."""
    return _execute_image_tool(state, "convertscaleabs", image_index=image_index, param=param, label=label)

def tool_draw_circle(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute draw_circle."""
    return _execute_image_tool(state, "draw_circle", image_index=image_index, param=param, label=label)

def tool_draw_grid(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute draw_grid."""
    return _execute_image_tool(state, "draw_grid", image_index=image_index, param=param, label=label)

def tool_distance_transform(state: AtomicState, image_index: int, param: Optional[Dict[str, Any]] = None, label: str = "") -> Dict[str, Any]:
    """Execute distance_transform."""
    return _execute_image_tool(state, "distance_transform", image_index=image_index, param=param, label=label)


def tool_peak_local_max(
    state: AtomicState,
    image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    """Execute peak_local_max with a dedicated double-output saver.

    Bypasses _execute_image_tool because _save_cv_image would downcast the
    16U markers sidecar via PIL .convert('RGB'). This function:
      - resolves mask_image_index -> _mask_path via _resolve_augmented_params
        (and pulls _mask_source_index for info traceability),
      - delegates the algorithm to _peak_local_max(main_path, mask_path, ...),
      - writes transformed_image_N.png (8U BGR viz, via _save_cv_image) AND
              transformed_image_N.markers.png (16U sidecar, via _save_markers_png),
      - registers only the viz in state.images.

    Note: image_width / image_height intentionally left as None when calling
    `_resolve_augmented_params`; peak_local_max never enters the crop/zoom_in
    sanity path. If a future revision adds such a check, pass the real dims.
    """
    _require_cv2()
    main_src = state.get_image(image_index)
    resolved = _resolve_augmented_params(
        state,
        "peak_local_max",
        image_index,
        param,
        image_width=None,
        image_height=None,
    )
    mask_path_str = resolved.pop("_mask_path", None)
    mask_source_index = resolved.pop("_mask_source_index", None)
    if mask_path_str is None:
        raise ValueError(
            "[peak_local_max] mask_image_index is required; the dispatcher must "
            "translate it to _mask_path before calling this executor."
        )
    mask_path = Path(mask_path_str)

    _mask, markers, peaks_yx, info = _peak_local_max(main_src, mask_path, resolved)

    out_path = state.next_out()                       # transformed_image_N.png
    markers_path = out_path.with_suffix(".markers.png")
    _save_markers_png(markers, markers_path)
    viz_bgr = _make_viz_for_peaks(_mask, peaks_yx)
    size = _save_cv_image(viz_bgr, out_path)
    new_index = state.add_image(out_path, label or f"peak_local_max from image {image_index + 1}")

    info["markers_path"] = str(markers_path)
    info["mask_source_path"] = str(mask_path)
    if mask_source_index is not None:
        # 1-based, mirrors what the model passed in
        info["mask_image_index"] = int(mask_source_index)
    msg = (
        f"Detected {len(peaks_yx)} peaks (threshold_rel={info['threshold_rel']}, "
        f"min_distance={info['min_distance']}). INFO: {json.dumps(info)}"
    )
    clean_message, info_split = _split_message_info(msg)
    return {
        "ok": "true",
        "tool_name": "peak_local_max",
        "op": "peak_local_max",
        "source_image_index": image_index + 1,
        "new_image_index": new_index + 1,
        "output_path": str(out_path),
        "label": label,
        "param": resolved,
        "message": clean_message,
        "info": info_split,
        "size": size,
    }


def tool_get_image_size(
    state: AtomicState,
    image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    """Return image dimensions without modifying state or saving any new image."""
    src_path = state.get_image(image_index)
    with _open(src_path) as img:
        width, height = img.size
    return {
        "ok": "true",
        "tool_name": "get_image_size",
        "label": label,
        "width": int(width),
        "height": int(height),
    }


TOOL_FUNCTIONS = {
    "colorspace_gray": tool_colorspace_gray,
    "colorspace_hsv": tool_colorspace_hsv,
    "colorspace_lab": tool_colorspace_lab,
    "resize": tool_resize,
    "rotate": tool_rotate,
    "translate": tool_translate,
    "flip": tool_flip,
    "autocontrast": tool_autocontrast,
    "blur": tool_blur,
    "sharpen": tool_sharpen,
    "threshold": tool_threshold,
    "morphology": tool_morphology,
    "gradients": tool_gradients,
    "canny": tool_canny,
    "pyramid": tool_pyramid,
    "contours": tool_contours,
    "draw_line": tool_draw_line,
    "contour_area": tool_contour_area,
    "arc_length": tool_arc_length,
    "approx_poly": tool_approx_poly,
    "histogram": tool_histogram,
    "dft": tool_dft,
    "template_match": tool_template_match,
    "hough_lines": tool_hough_lines,
    "hough_circles": tool_hough_circles,
    "watershed": tool_watershed,
    "grabcut": tool_grabcut,
    "features": tool_features,
    "denoise": tool_denoise,
    "inpaint": tool_inpaint,
    "inrange_color": tool_inrange_color,
    "crop": tool_crop,
    "zoom_in": tool_zoom_in,
    "invert": tool_invert,
    "floodfill": tool_floodfill,
    "connected_components_with_stats": tool_connected_components_with_stats,
    "convertscaleabs": tool_convertscaleabs,
    "draw_circle": tool_draw_circle,
    "draw_grid": tool_draw_grid,
    "distance_transform": tool_distance_transform,
    "peak_local_max": tool_peak_local_max,
    "get_image_size": tool_get_image_size,
}


SINGLE_TOOL_SPECS = [
    {
        "name": "colorspace_gray",
        "description": "Converts the image to a different color space (grayscale, HSV, or LAB). Useful for enhancing contrast or isolating specific color channels.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "colorspace_hsv",
        "description": "Converts the image to HSV and returns the HSV array as a 3-channel image through the existing save/visualization path.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "colorspace_lab",
        "description": "Converts the image to LAB and returns the LAB array as a 3-channel image through the existing save/visualization path.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "resize",
        "description": "Resizes the image to specified dimensions, by an arbitrary scale factor, or by a preset scale (half or double). You can specify any positive integer width and height (recommended range: 1-10000 pixels). Returns detailed size information including original and new dimensions.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "width": {
                            "type": "integer",
                            "description": "Target output width in pixels when not using scale or preset. Must be positive; use together with height."
                        },
                        "height": {
                            "type": "integer",
                            "description": "Target output height in pixels when not using scale or preset. Must be positive; use together with width."
                        },
                        "scale": {
                            "type": "number",
                            "description": "Multiplicative resize factor applied to both dimensions. Values below 1 shrink the image; values above 1 enlarge it. Examples: 0.5, 1.5, 2.0."
                        },
                        "preset": {
                            "type": "string",
                            "description": "Convenience resize preset. Use 'half' to downsample to 50% or 'double' to enlarge to 200%."
                        }
                    },
                    "required": [],
                    "anyOf": [
                        {"required": ["width", "height"]},
                        {"required": ["scale"]},
                        {"required": ["preset"]},
                    ],
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "rotate",
        "description": "Rotates the image by specified angle in degrees (clockwise). Supports arbitrary angles (e.g., 45, 90, 180, 270, etc.). The output image will be resized to fit the entire rotated content. Returns rotation details including angle, center point, and size changes.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "angle": {
                            "type": "number",
                            "description": "Rotation angle in degrees (clockwise). Can be any number, e.g., 45, 90, 180, 270, etc."
                        }
                    },
                    "required": [
                        "angle"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "translate",
        "description": "Shifts the image by a specified number of pixels in the specified direction (left, right, up, or down). You can specify any positive integer distance (recommended range: 1-10000 pixels). Default distance is 32 pixels. Returns translation details including direction, distance, and translation vector.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "direction": {
                            "type": "string",
                            "description": "Direction to shift image content: 'left', 'right', 'up', or 'down'. Newly exposed pixels are filled by OpenCV border behavior."
                        },
                        "distance": {
                            "type": "integer",
                            "description": "Number of pixels to move the image content in the selected direction. Default: 32; larger values reveal more border area."
                        }
                    }
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "flip",
        "description": "Flips the image horizontally, vertically, or in both directions.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "direction": {
                            "type": "string",
                            "description": "Flip direction: 'horizontal' mirrors left-right, 'vertical' mirrors top-bottom, and 'both' applies both axes."
                        }
                    }
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "blur",
        "description": "Applies blurring to reduce noise or smooth the image. Supports multiple blur methods: average (simple box blur), gaussian (weighted blur), median (good for salt-pepper noise), and bilateral (edge-preserving). Returns blur method and parameter details.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "method": {
                            "type": "string",
                            "description": "Blur method: 'average'/'avg' (simple box blur), 'gaussian' (weighted blur, default), 'median' (good for salt-pepper noise), 'bilateral' (edge-preserving). Model can decide the value."
                        },
                        "ksize": {
                            "type": "integer",
                            "description": "Kernel size (must be odd, 3-51). Used for average, gaussian, and median blur. Default: 5"
                        },
                        "sigma_x": {
                            "type": "number",
                            "description": "Gaussian kernel standard deviation in X direction (0-10). Only for gaussian blur. Default: 0 (auto-calculated from ksize)"
                        },
                        "sigma_y": {
                            "type": "number",
                            "description": "Gaussian kernel standard deviation in Y direction (0-10). Only for gaussian blur. Default: 0 (auto-calculated from ksize)"
                        },
                        "d": {
                            "type": "integer",
                            "description": "Diameter of pixel neighborhood (1-50). Only for bilateral filter. Default: 9"
                        },
                        "sigma_color": {
                            "type": "number",
                            "description": "Filter sigma in color space (1-200). Only for bilateral filter. Default: 75"
                        },
                        "sigma_space": {
                            "type": "number",
                            "description": "Filter sigma in coordinate space (1-200). Only for bilateral filter. Default: 75"
                        }
                    },
                    "required": [
                        "method",
                        "ksize"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "threshold",
        "description": "Applies thresholding to create a binary image. Supports multiple color modes (grayscale or BGR channel-wise) and various threshold methods.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Thresholding algorithm. 'otsu' chooses a global threshold automatically; 'binary' and 'binary_inv' use threshold_value; 'adaptive_mean'/'adaptive_gaussian' handle uneven lighting; 'trunc' and 'tozero' preserve partial intensity information."
                        },
                        "invert": {
                            "type": "boolean",
                            "description": "Invert the thresholded result after processing. Default: false; set true when foreground/background polarity is reversed."
                        },
                        "color_mode": {
                            "type": "string",
                            "description": "Color processing mode. 'grayscale' thresholds luminance as one channel; 'bgr' thresholds selected BGR channels independently. Default: 'grayscale'."
                        },
                        "threshold_value": {
                            "type": "integer",
                            "description": "Manual cutoff intensity for binary, binary_inv, trunc, and tozero modes. Pixels are compared against this 0-255 value; default: 127."
                        },
                        "adaptive_block_size": {
                            "type": "integer",
                            "description": "Odd local neighborhood size for adaptive thresholding. Larger values smooth over broader illumination changes; default: 11, range: 3-101."
                        },
                        "adaptive_constant": {
                            "type": "integer",
                            "description": "Constant subtracted from the adaptive local mean/weighted mean. Larger values make fewer pixels turn white; default: 2."
                        },
                        "channels": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "BGR channel indices to process when color_mode='bgr': 0=blue, 1=green, 2=red. Default: [0, 1, 2]."
                        }
                    },
                    "required": [
                        "mode"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "morphology",
        "description": "Applies morphological operations (erode, dilate, open, close) with flexible kernel size and shape.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "op": {
                            "type": "string",
                            "description": "Morphological operation. 'erode' shrinks bright regions, 'dilate' expands them, 'open' removes small bright noise, and 'close' fills small dark gaps. Default: 'open'."
                        },
                        "kernel_size": {
                            "type": "integer",
                            "description": "Size of the structuring element. Larger kernels make the operation stronger; even values are rounded up to odd. Default: 3, range: 3-21."
                        },
                        "iterations": {
                            "type": "integer",
                            "description": "Number of times to repeat the morphology operation. More iterations increase the effect; default: 1, range: 1-10."
                        },
                        "kernel_shape": {
                            "type": "string",
                            "description": "Structuring element shape. 'rect' affects square neighborhoods; 'ellipse' is gentler on rounded objects. Default: 'rect'."
                        }
                    }
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "gradients",
        "description": "Computes gradient images using Sobel (x or y direction) or Laplacian operator.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Gradient operator to visualize edges: 'sobel_x' emphasizes vertical edges, 'sobel_y' emphasizes horizontal edges, and 'laplacian' emphasizes edges in all directions."
                        }
                    },
                    "required": [
                        "mode"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "canny",
        "description": "Detects edges using Canny edge detector. Supports preset thresholds or custom values, and can deal with grayscale or individual BGR channels.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "preset": {
                            "type": "string",
                            "description": "Preset Canny sensitivity. 'low' detects more weak edges, 'high' keeps only stronger edges, and 'medium' is the default. Custom threshold_low and threshold_high override this."
                        },
                        "threshold_low": {
                            "type": "integer",
                            "description": "Lower Canny hysteresis threshold. Smaller values include weaker/fainter edges; used only when threshold_high is also provided. Range: 0-255."
                        },
                        "threshold_high": {
                            "type": "integer",
                            "description": "Upper Canny hysteresis threshold. Larger values require stronger edges; used only when threshold_low is also provided. Range: 0-255."
                        },
                        "color_mode": {
                            "type": "string",
                            "description": "Edge detection mode. 'grayscale' detects luminance edges; 'bgr' detects edges on selected color channels separately. Default: 'grayscale'."
                        },
                        "channels": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "BGR channel indices to process when color_mode='bgr': 0=blue, 1=green, 2=red. Default: [0, 1, 2]."
                        }
                    }
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "pyramid",
        "description": "Applies image pyramid operations (upsample or downsample by one level). Returns size information.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Pyramid operation. 'pyr_down' downsamples by one level after smoothing; 'pyr_up' upsamples by one level. Useful for changing scale before visual inspection."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "contours",
        "description": "Finds contours using Canny edges and returns bounding boxes/areas. Helpful for locating shapes before further analysis.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Contour retrieval mode. 'external' returns only outer contours; 'list' also returns nested/internal contours. Default: 'external'."
                        },
                        "canny_low": {
                            "type": "integer",
                            "description": "Lower Canny threshold used to create the edge map before finding contours. Lower values detect weaker edges and may create more contours. Default: 100."
                        },
                        "canny_high": {
                            "type": "integer",
                            "description": "Upper Canny threshold used to create the edge map before finding contours. Higher values keep only stronger edges and may reduce contours. Default: 200."
                        },
                        "rank": {
                            "type": "integer",
                            "description": "Optional area rank of a single contour to return after sorting by area in descending order. Use 1 for the largest contour."
                        },
                        "max_contours": {
                            "type": "integer",
                            "description": "Maximum number of largest contours to include when rank is not set. Use 0 or a negative value to keep all. Default: 20."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "draw_line",
        "description": "Draws a line segment between two points with configurable color and thickness.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "x1": {
                            "type": "integer",
                            "description": "X coordinate of the line start point in pixels, measured from the left edge."
                        },
                        "y1": {
                            "type": "integer",
                            "description": "Y coordinate of the line start point in pixels, measured from the top edge."
                        },
                        "x2": {
                            "type": "integer",
                            "description": "X coordinate of the line end point in pixels, measured from the left edge."
                        },
                        "y2": {
                            "type": "integer",
                            "description": "Y coordinate of the line end point in pixels, measured from the top edge."
                        },
                        "color": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Line color as [B, G, R] channel values in 0-255. Default: [0, 255, 0] (green)."
                        },
                        "thickness": {
                            "type": "integer",
                            "description": "Line thickness in pixels. Values below 1 are clamped to 1; default: 2."
                        }
                    },
                    "required": [
                        "x1",
                        "x2",
                        "y1",
                        "y2"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "contour_area",
        "description": "Calculates contour areas using cv2.contourArea and overlays the values near each contour. Useful for comparing object sizes.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Contour retrieval mode. 'external' measures only outer contours; 'list' also measures nested/internal contours. Default: 'external'."
                        },
                        "canny_low": {
                            "type": "integer",
                            "description": "Lower Canny threshold used before contour extraction. Lower values include weaker edges and can increase measured contours. Default: 100."
                        },
                        "canny_high": {
                            "type": "integer",
                            "description": "Upper Canny threshold used before contour extraction. Higher values require stronger edges and can reduce measured contours. Default: 200."
                        },
                        "rank": {
                            "type": "integer",
                            "description": "Optional area rank of the contour to measure after sorting largest to smallest. Use 1 for the largest contour."
                        },
                        "max_contours": {
                            "type": "integer",
                            "description": "Maximum number of largest contours to measure when rank is not set. Default: 20."
                        },
                        "color": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Overlay color for measured contours and text as [B, G, R]. Default: [255, 0, 0] (blue)."
                        },
                        "thickness": {
                            "type": "integer",
                            "description": "Contour outline thickness in pixels for the overlay. Values below 1 are clamped to 1; default: 2."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "arc_length",
        "description": "Computes contour perimeters using cv2.arcLength and overlays the values. Helps measure object outlines.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Contour retrieval mode. 'external' measures only outer contours; 'list' also measures nested/internal contours. Default: 'external'."
                        },
                        "canny_low": {
                            "type": "integer",
                            "description": "Lower Canny threshold used before contour extraction. Lower values include weaker edges and can increase measured contours. Default: 100."
                        },
                        "canny_high": {
                            "type": "integer",
                            "description": "Upper Canny threshold used before contour extraction. Higher values require stronger edges and can reduce measured contours. Default: 200."
                        },
                        "rank": {
                            "type": "integer",
                            "description": "Optional area rank of the contour to measure after sorting largest to smallest. Use 1 for the largest contour."
                        },
                        "max_contours": {
                            "type": "integer",
                            "description": "Maximum number of largest contours to measure when rank is not set. Default: 20."
                        },
                        "color": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Overlay color for measured contours and text as [B, G, R]. Default: [0, 0, 255] (red)."
                        },
                        "thickness": {
                            "type": "integer",
                            "description": "Contour outline thickness in pixels for the overlay. Values below 1 are clamped to 1; default: 2."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "approx_poly",
        "description": "Approximates contours with fewer points using cv2.approxPolyDP (epsilon_ratio controls simplification). Great for polygonal shape summaries.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Contour retrieval mode. 'external' simplifies only outer contours; 'list' also includes nested/internal contours. Default: 'external'."
                        },
                        "canny_low": {
                            "type": "integer",
                            "description": "Lower Canny threshold used before contour extraction. Lower values include weaker edges and can increase polygons. Default: 100."
                        },
                        "canny_high": {
                            "type": "integer",
                            "description": "Upper Canny threshold used before contour extraction. Higher values require stronger edges and can reduce polygons. Default: 200."
                        },
                        "rank": {
                            "type": "integer",
                            "description": "Optional area rank of the contour to simplify after sorting largest to smallest. Use 1 for the largest contour."
                        },
                        "max_contours": {
                            "type": "integer",
                            "description": "Maximum number of largest contours to simplify when rank is not set. Default: 20."
                        },
                        "epsilon_ratio": {
                            "type": "number",
                            "description": "Simplification tolerance as a fraction of contour perimeter. Larger values produce fewer polygon vertices; default: 0.02."
                        },
                        "color": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Overlay color for approximated polygons and point-count labels as [B, G, R]. Default: [255, 0, 255] (magenta)."
                        },
                        "thickness": {
                            "type": "integer",
                            "description": "Polygon outline thickness in pixels for the overlay. Values below 1 are clamped to 1; default: 2."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "histogram",
        "description": "Applies histogram equalization or CLAHE to enhance image contrast. Supports multiple color modes (grayscale, BGR, HSV) and flexible channel selection to preserve color information or deal with specific channels.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Contrast enhancement method. 'equalize' applies global histogram equalization; 'clahe' applies local adaptive equalization to avoid over-amplifying the whole image."
                        },
                        "color_mode": {
                            "type": "string",
                            "description": "Color space used for equalization. 'grayscale' processes luminance only; 'bgr' can process selected channels; 'hsv' always enhances the V/value channel. Default: 'grayscale'."
                        },
                        "channels": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "BGR channel indices to equalize when color_mode is 'bgr': 0=blue, 1=green, 2=red. Ignored for HSV, which always enhances V/value only. Default for BGR: [0, 1, 2]."
                        },
                        "clip_limit": {
                            "type": "number",
                            "description": "CLAHE contrast limiting threshold. Higher values increase local contrast but may amplify noise. Default: 2.0."
                        },
                        "tile_grid_size": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "CLAHE tile grid as [columns, rows]. Smaller tiles enhance more local contrast; larger tiles behave closer to global equalization. Default: [8, 8]."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "dft",
        "description": "Computes and visualizes the Discrete Fourier Transform magnitude spectrum.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "template_match",
        "description": "Matches a template image within the source image. Returns match score and bounding box coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "template_path": {
                            "type": "string",
                            "description": "Local filesystem path to the template image to search for. Use template_image_index instead when the template already exists in the current image state."
                        },
                        "method": {
                            "type": "string",
                            "description": "Template matching score method. Default: 'ccorr'. 'ccorr' uses normalized correlation, 'ccoeff' uses normalized correlation coefficient, and 'sqdiff' treats lower scores as better matches."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "hough_lines",
        "description": "Detects line segments in the image using Hough transform. Returns line coordinates and lengths. By default uses stricter parameters to reduce false positives. You can adjust threshold (higher = stricter, fewer lines) and minLineLength (higher = longer lines only) to control detection sensitivity.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "threshold": {
                            "type": "integer",
                            "description": "Hough accumulator vote threshold. Higher values require stronger line evidence and return fewer segments. Default: 80."
                        },
                        "minLineLength": {
                            "type": "integer",
                            "description": "Minimum accepted line segment length in pixels. Increase to ignore short fragments; default: 50."
                        },
                        "maxLineGap": {
                            "type": "integer",
                            "description": "Maximum gap in pixels that can be bridged between collinear edge segments. Larger values merge broken lines; default: 10."
                        },
                        "canny_low": {
                            "type": "integer",
                            "description": "Lower Canny threshold for the edge map passed to HoughLinesP. Lower values include weaker edges and may create more line candidates. Default: 80."
                        },
                        "canny_high": {
                            "type": "integer",
                            "description": "Upper Canny threshold for the edge map passed to HoughLinesP. Higher values require stronger edges and may reduce line candidates. Default: 200."
                        },
                        "max_lines": {
                            "type": "integer",
                            "description": "Maximum number of longest detected line segments to return in metadata. Use 0 or a negative value to keep all. Default: 20."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "hough_circles",
        "description": "Detects circles in the image using Hough transform. Returns circle centers and radii. By default uses stricter parameters to reduce false positives. You can adjust param2 (higher = stricter, fewer circles) and minDist (higher = circles must be farther apart) to control detection sensitivity.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "dp": {
                            "type": "number",
                            "description": "Inverse ratio of accumulator resolution to image resolution for HoughCircles. Larger values use a coarser accumulator and may miss precise centers. Default: 1.2."
                        },
                        "minDist": {
                            "type": "integer",
                            "description": "Minimum distance in pixels between detected circle centers. Increase to suppress duplicate nearby circles; default: 50."
                        },
                        "param1": {
                            "type": "integer",
                            "description": "Upper Canny edge threshold used internally by HoughCircles. Higher values keep only stronger circle edges. Default: 100."
                        },
                        "param2": {
                            "type": "integer",
                            "description": "Accumulator threshold for circle center detection. Higher values are stricter and return fewer circles; default: 50."
                        },
                        "minRadius": {
                            "type": "integer",
                            "description": "Minimum circle radius in pixels to detect. Increase to ignore small circular noise; default: 10."
                        },
                        "maxRadius": {
                            "type": "integer",
                            "description": "Maximum circle radius in pixels to detect. Use 0 for no upper radius limit; default: 0."
                        },
                        "max_circles": {
                            "type": "integer",
                            "description": "Maximum number of largest-radius detected circles to return in metadata. Default: 20."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "watershed",
        "description": "Applies marker-based watershed segmentation. If `markers_image_index` is provided, the dispatcher resolves it to the sibling sidecar `<basename>.markers.png` (16-bit single-channel; produced by peak_local_max) and passes the int32 label image as the second argument of `cv2.watershed`. The tool's own `image_index` supplies the topology source (must be 8-bit BGR). When `markers_image_index` is supplied, only `num_regions` is reported; the per-label list is omitted to keep responses compact. If `markers_image_index` is not provided, falls back to the legacy auto-marker pipeline (Otsu threshold + distance-transform + ratio threshold) controlled by `max_regions` -- old call sites keep their original behavior.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "max_regions": {
                            "type": "integer",
                            "description": "Maximum number of watershed region labels to include in returned metadata (legacy auto-marker path only). Default: 20; the visualization still marks all detected boundaries."
                        },
                        "markers_image_index": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Optional 1-based index of a peak_local_max visualization. The dispatcher looks for the sibling sidecar <basename>.markers.png (16U single-channel) and raises if it is missing. When omitted, the legacy auto-marker pipeline runs."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "distance_transform",
        "description": "Computes the per-pixel distance from each foreground pixel to the nearest background pixel (cv2.distanceTransform). Input must be a binary foreground mask (or near-binary); output is an 8-bit normalized grayscale visualization where brighter = farther from boundary. Intended to feed peak_local_max + watershed for splitting touching round objects.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mask_threshold": {
                            "type": "integer",
                            "description": "Pixels > this threshold are treated as foreground. Default: 0 (use any non-zero pixel)."
                        },
                        "distance_type": {
                            "type": "string",
                            "description": "Distance metric: 'l2' (Euclidean, default), 'l1' (cityblock), or 'c' (Chebyshev)."
                        },
                        "mask_size": {
                            "type": "integer",
                            "description": "OpenCV mask sizes: 0, 3, or 5. Current build accepts all three for L1/L2/C; L2+5 is recommended."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "peak_local_max",
        "description": "Finds local maxima in a single-channel scalar field (typically the 8U distance-transform visualization) and emits cv2.watershed-compatible seed markers. Main output is an 8-bit BGR visualization (red dots at peaks + 'peaks=N' text) for VLM inspection; the integer-valued markers are written to a 16-bit single-channel sidecar PNG <basename>.markers.png and consumed by watershed via markers_image_index.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "min_distance": {
                            "type": "integer",
                            "description": "Minimum pixel separation between peaks (~ minimum object radius). Default: 5."
                        },
                        "threshold_rel": {
                            "type": "number",
                            "description": "Keep peaks where dist >= threshold_rel * max(dist). Default: 0.4. Distance is re-computed in float32 from the mask internally."
                        },
                        "threshold_abs": {
                            "type": "number",
                            "description": "Optional absolute distance cutoff. Coexists with threshold_rel: effective threshold = max(threshold_abs, threshold_rel * dist.max())."
                        },
                        "exclude_border": {
                            "type": "integer",
                            "description": "Drop peaks within this many pixels of the image border to suppress false maxima. Default: 0 (recommend >=1)."
                        },
                        "max_peaks": {
                            "type": "integer",
                            "description": "Optional cap on returned peaks (sorted by distance value descending). Default: null (no cap)."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "grabcut",
        "description": "Performs foreground/background segmentation using GrabCut algorithm with preset rectangle. Returns foreground pixel statistics.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "preset": {
                            "type": "string",
                            "description": "Initial GrabCut rectangle preset. 'tight' assumes the foreground is near the center and smaller; 'loose' includes more border context; 'center' is the default balanced crop."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "features",
        "description": "Detects and draws keypoints using various feature detection methods (harris, shi_tomasi, sift, surf, fast, brief, orb). Returns keypoint coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "method": {
                            "type": "string",
                            "description": "Feature detector to run. Corner detectors ('harris', 'shi_tomasi') suit geometric corners; SIFT/SURF/ORB/BRIEF are local keypoint descriptors; FAST is a fast corner detector."
                        },
                        "max_points": {
                            "type": "integer",
                            "description": "Maximum number of strongest keypoint coordinates to include in the text/metadata output. Default: 50."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "denoise",
        "description": "Applies fast non-local means denoising. Supports grayscale, color, or per-channel.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Denoising mode. 'fast_means_color' denoises color images jointly; 'fast_means_gray' converts to grayscale first; 'fast_means_bgr_channel' denoises selected BGR channels independently. Default: 'fast_means_color'."
                        },
                        "h": {
                            "type": "number",
                            "description": "Filter strength for luminance or grayscale denoising. Larger values remove more noise but can smooth details. Default: 10, range: 1-50."
                        },
                        "h_color": {
                            "type": "number",
                            "description": "Filter strength for color components in fast_means_color mode. Larger values smooth color noise more aggressively. Default: 10, range: 1-50."
                        },
                        "template_window": {
                            "type": "integer",
                            "description": "Odd patch size used to compare local neighborhoods. Larger windows are smoother but slower and may blur texture. Default: 7, range: 3-21."
                        },
                        "search_window": {
                            "type": "integer",
                            "description": "Odd search window size for similar patches. Larger windows can improve denoising at higher cost. Default: 21, range: 3-31."
                        },
                        "channels": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "BGR channel indices to denoise when mode='fast_means_bgr_channel': 0=blue, 1=green, 2=red. Default: [0, 1, 2]."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "inpaint",
        "description": "Inpaints (fills) regions in the image using automatically generated mask. Supports custom parameters for mask generation and inpainting method.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "preset": {
                            "type": "string",
                            "description": "Mask generation strategy. 'canny' inpaints edge-like structures detected by Canny; 'threshold' inpaints bright regions selected by threshold_value. Default: 'canny'."
                        },
                        "canny_low": {
                            "type": "integer",
                            "description": "Lower Canny threshold used to build the inpaint mask when preset='canny'. Lower values mark more weak edges for filling. Default: 100, range: 0-255."
                        },
                        "canny_high": {
                            "type": "integer",
                            "description": "Upper Canny threshold used to build the inpaint mask when preset='canny'. Higher values keep only stronger edges in the mask. Default: 200, range: 0-255."
                        },
                        "threshold_value": {
                            "type": "integer",
                            "description": "Gray-level cutoff for building the inpaint mask when preset='threshold'. Pixels above this value are filled. Default: 127, range: 0-255."
                        },
                        "radius": {
                            "type": "integer",
                            "description": "Neighborhood radius in pixels used by the inpainting algorithm. Larger values blend over wider areas but can smear detail. Default: 3, range: 1-10."
                        },
                        "method": {
                            "type": "string",
                            "description": "Inpainting algorithm. 'telea' is fast and works well for small defects; 'ns' uses Navier-Stokes style propagation and may preserve linear structures differently. Default: 'telea'."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "inrange_color",
        "description": "Creates a binary mask of pixels whose colors fall within a given range (HSV or BGR). Default returns the binary mask itself; pass `output_format='masked_image'` to instead get the original image with non-matching pixels zeroed out.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "colorspace": {
                            "type": "string",
                            "description": "Color space used for range masking. 'hsv' is usually easier for selecting hues under changing brightness; 'bgr' uses raw image channels. Default: 'hsv'."
                        },
                        "lower": {
                            "type": "array",
                            "items": {
                                "type": "number"
                            },
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Required lower bound [h, s, v] for HSV or [b, g, r] for BGR. HSV uses H in 0-179 and S/V in 0-255; BGR channels use 0-255. Each lower value must be <= the corresponding upper value."
                        },
                        "upper": {
                            "type": "array",
                            "items": {
                                "type": "number"
                            },
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Required upper bound [h, s, v] for HSV or [b, g, r] for BGR. HSV uses H in 0-179 and S/V in 0-255; BGR channels use 0-255. Each upper value must be >= the corresponding lower value."
                        },
                        "output_format": {
                            "type": "string",
                            "description": "'mask' (default) or 'masked_image'. Other values raise ValueError."
                        }
                    },
                    "required": [
                        "lower",
                        "upper"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "crop",
        "description": "Crops a rectangular region from the image using absolute pixel coordinates {x1, y1, x2, y2}. Top-left is (x1, y1) inclusive; bottom-right is (x2, y2) exclusive. Call get_image_size first if you do not know the image dimensions.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "x1": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Top-left pixel x of the rectangle (absolute pixels). Must satisfy 0 <= x1 < x2 <= image_width."
                        },
                        "y1": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Top-left pixel y of the rectangle (absolute pixels). Must satisfy 0 <= y1 < y2 <= image_height."
                        },
                        "x2": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Bottom-right pixel x of the rectangle (absolute pixels, exclusive). Must satisfy x1 < x2 <= image_width."
                        },
                        "y2": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Bottom-right pixel y of the rectangle (absolute pixels, exclusive). Must satisfy y1 < y2 <= image_height."
                        }
                    },
                    "required": [
                        "x1",
                        "y1",
                        "x2",
                        "y2"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "zoom_in",
        "description": "Zooms into a rectangular region using absolute pixel coordinates {x1, y1, x2, y2} and optionally resizes the cropped region. Call get_image_size first if you do not know the image dimensions.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "x1": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Top-left pixel x of the zoom region (absolute pixels). Must satisfy 0 <= x1 < x2 <= image_width."
                        },
                        "y1": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Top-left pixel y of the zoom region (absolute pixels). Must satisfy 0 <= y1 < y2 <= image_height."
                        },
                        "x2": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Bottom-right pixel x of the zoom region (absolute pixels, exclusive). Must satisfy x1 < x2 <= image_width."
                        },
                        "y2": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Bottom-right pixel y of the zoom region (absolute pixels, exclusive). Must satisfy y1 < y2 <= image_height."
                        },
                        "scale": {
                            "type": "number",
                            "description": "Optional scale factor for resizing the cropped region. Must be > 0 and <= 10."
                        },
                        "target_width": {
                            "type": "integer",
                            "description": "Optional target output width in pixels. Use together with target_height or defaults to the crop width."
                        },
                        "target_height": {
                            "type": "integer",
                            "description": "Optional target output height in pixels. Use together with target_width or defaults to the crop height."
                        }
                    },
                    "required": [
                        "x1",
                        "y1",
                        "x2",
                        "y2"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "floodfill",
        "description": "Performs flood fill operation starting from a seed point. Fills connected pixels with similar color values. Useful for region segmentation and filling enclosed areas.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "x": {
                            "type": "integer",
                            "description": "X coordinate of the flood-fill seed pixel. The filled region grows from this point among similar neighboring pixels."
                        },
                        "y": {
                            "type": "integer",
                            "description": "Y coordinate of the flood-fill seed pixel. The filled region grows from this point among similar neighboring pixels."
                        },
                        "loDiff": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Allowed negative color difference from the seed/reference pixel as [B, G, R]. Larger values make the fill include darker or lower-channel neighboring pixels. Default: [10, 10, 10]."
                        },
                        "upDiff": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Allowed positive color difference from the seed/reference pixel as [B, G, R]. Larger values make the fill include brighter or higher-channel neighboring pixels. Default: [10, 10, 10]."
                        },
                        "newVal": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Replacement color painted into the filled region as [B, G, R]. Default: [0, 255, 0] (green)."
                        },
                        "flags": {
                            "type": "integer",
                            "description": "OpenCV floodFill flags controlling connectivity and comparison mode. Default uses 4-connected fixed-range filling."
                        }
                    },
                    "required": [
                        "x",
                        "y"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "connected_components_with_stats",
        "description": "Finds and analyzes connected components in a binary image. Returns statistics including bounding boxes, areas, and centroids for each component. Useful for object detection and region analysis.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "threshold_mode": {
                            "type": "string",
                            "description": "How to obtain the binary image before connected-components analysis. 'otsu' auto-thresholds, 'binary' uses threshold_value, and 'none' treats the current grayscale image as already binary."
                        },
                        "threshold_value": {
                            "type": "integer",
                            "description": "Manual cutoff intensity used when threshold_mode='binary'. Pixels above this value are foreground. Default: 127."
                        },
                        "connectivity": {
                            "type": "integer",
                            "description": "Pixel neighborhood used to join foreground regions. 4 connects only horizontal/vertical neighbors; 8 also connects diagonals. Default: 8."
                        },
                        "max_components": {
                            "type": "integer",
                            "description": "Maximum number of largest connected components to report in metadata. Default: 20."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "convertscaleabs",
        "description": "Converts image to absolute value and scales it to 0-255 range. Useful for visualizing gradient images or other signed data. Applies scaling and offset transformations.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "alpha": {
                            "type": "number",
                            "description": "Multiplicative scale factor applied before absolute conversion. Increase to amplify weak gradients or low-contrast values. Default: 1.0."
                        },
                        "beta": {
                            "type": "number",
                            "description": "Additive offset applied before absolute conversion. Use to brighten or shift values before clipping to 0-255. Default: 0."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "draw_circle",
        "description": "Draws a circle on the image at specified center coordinates with given radius. Supports customizable color and thickness. Useful for marking circular regions or objects.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "x": {
                            "type": "integer",
                            "description": "X coordinate of the circle center in pixels, measured from the left edge."
                        },
                        "y": {
                            "type": "integer",
                            "description": "Y coordinate of the circle center in pixels, measured from the top edge."
                        },
                        "radius": {
                            "type": "integer",
                            "description": "Circle radius in pixels. Must be positive and should fit the region you want to mark."
                        },
                        "color": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Circle color as [B, G, R] channel values in 0-255. Default: [0, 255, 0] (green)."
                        },
                        "thickness": {
                            "type": "integer",
                            "description": "Circle outline thickness in pixels. Use -1 to draw a filled circle; default: 2."
                        }
                    },
                    "required": [
                        "x",
                        "y",
                        "radius"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "draw_grid",
        "description": "Overlays a regular grid on the image by splitting it into a specified number of rows and columns. Useful for spatial reasoning, region localization, coarse measurement, and visual reference.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "rows": {
                            "type": "integer",
                            "description": "Number of row partitions. The image height is divided evenly into this many rows."
                        },
                        "cols": {
                            "type": "integer",
                            "description": "Number of column partitions. The image width is divided evenly into this many columns."
                        },
                        "color": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Grid line and label color as [B, G, R] channel values in 0-255. Default: [0, 255, 0] (green)."
                        },
                        "thickness": {
                            "type": "integer",
                            "description": "Grid line thickness in pixels. Larger values make cell boundaries easier to see on high-resolution images. Default: 1."
                        },
                        "show_border": {
                            "type": "boolean",
                            "description": "Whether to draw the outer image border together with internal grid lines, default true"
                        },
                        "label_mode": {
                            "type": "string",
                            "description": "Optional grid labels. 'none' draws only lines; 'grid_index' labels cells as row/column; 'pixel' labels grid intersections with pixel coordinates. Default: 'none'."
                        },
                        "font_scale": {
                            "type": "number",
                            "description": "OpenCV font scale for grid labels when label_mode is enabled. Increase for large images or reduce when labels overlap. Default: 0.5."
                        }
                    },
                    "required": [
                        "rows",
                        "cols"
                    ]
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "autocontrast",
        "description": "Applies automatic contrast stretching by clipping a configurable percentage from the low and high ends of each channel histogram.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "cutoff": {
                            "type": "number",
                            "description": "Percentage clipped from the low and high ends of each channel histogram before stretching contrast. Higher values increase contrast but may lose highlights/shadows. Default: 0."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "sharpen",
        "description": "Sharpens the image using an unsharp-mask style blend. Useful for enhancing local edges and fine detail.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {
                        "strength": {
                            "type": "number",
                            "description": "Amount of unsharp-mask sharpening to apply. 0 leaves the image unchanged; higher values enhance edges but can create halos. Default: 1.0, range: 0-5."
                        }
                    },
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "invert",
        "description": "Inverts the image colors. Useful for polarity reversal, quick contrast inspection, and binary-style preprocessing.",
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    },
    {
        "name": "get_image_size",
        "description": (
            "Returns the actual pixel dimensions (width, height) of the image at image_index. "
            "Use this BEFORE calling crop or zoom_in so that x1/y1/x2/y2 are valid absolute "
            "pixel coordinates. Does not modify or generate any image."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "param": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            "required": [
                "param"
            ]
        }
    }
]


IMAGE_INDEX_PARAM: Dict[str, Any] = {
    "type": "integer",
    "description": (
        "1-based index of the image to operate on in the current image registry. "
        "Original input images are 1..N (input order); tool-generated images "
        "are appended starting from N+1."
    ),
    "minimum": 1,
}
LABEL_PARAM: Dict[str, Any] = {
    "type": "string",
    "description": "Optional description for why this tool call is being made.",
}


def _patch_schema_for_atomic(tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
    schema = copy.deepcopy(parameters)
    props = copy.deepcopy(schema.get("properties", {}))
    props.pop("image", None)
    props.pop("image_index", None)

    param_schema = props.get("param")
    if isinstance(param_schema, dict):
        param_props = param_schema.setdefault("properties", {})
        param_schema.setdefault("required", [])
        if tool_name == "template_match":
            param_props["template_image_index"] = {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Optional 1-based index for the template image in the current image registry. "
                    "If provided, it is resolved to template_path automatically."
                ),
            }
            param_schema["anyOf"] = [
                {"required": ["template_path"]},
                {"required": ["template_image_index"]},
            ]
        if tool_name == "peak_local_max":
            param_props["mask_image_index"] = {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Required 1-based index pointing to the binary foreground mask "
                    "(e.g. the inrange_color output). The dispatcher resolves it to "
                    "_mask_path automatically. image_index should point to the "
                    "distance_transform visualization of the same mask."
                ),
            }
            param_schema["required"] = _normalize_required(
                list(param_schema.get("required", [])) + ["mask_image_index"]
            )

    schema["properties"] = {
        "image_index": copy.deepcopy(IMAGE_INDEX_PARAM),
        **props,
        "label": copy.deepcopy(LABEL_PARAM),
    }
    required = [
        "image_index" if item in {"image", "image_index"} else item
        for item in schema.get("required", [])
    ]
    schema["required"] = _normalize_required(["image_index", *required])
    return schema


def build_atomic_tools_schema() -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    for spec in SINGLE_TOOL_SPECS:
        description = spec["description"].strip()
        description = f"{description} Use image_index to reference the source image in the current state."
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": description,
                    "parameters": _patch_schema_for_atomic(spec["name"], spec["parameters"]),
                },
            }
        )
    return tools


def build_single_tools_schema() -> List[Dict[str, Any]]:
    return build_atomic_tools_schema()


_RESERVED_TOP_LEVEL_KEYS = {"image_index", "label", "param"}


# Whitelist of single-tool nested image-registry references that must be
# translated from 1-based (model view) to 0-based (internal). Add new entries
# here when a single-image tool introduces another image-id parameter.
_SINGLE_NESTED_IMAGE_REF_KEYS = {
    "template_image_index",
    "markers_image_index",
    "mask_image_index",
}


def execute_tool_call(state: AtomicState, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    fn = TOOL_FUNCTIONS.get(tool_name)
    if fn is None:
        raise ValueError(f"Unsupported single-image tool '{tool_name}'.")
    if "image_index" not in arguments:
        raise ValueError(f"Tool '{tool_name}' requires image_index.")

    raw_image_index = int(arguments["image_index"])
    if not (1 <= raw_image_index <= len(state.images)):
        raise ValueError(
            f"Invalid image_index {raw_image_index}. "
            f"Valid range: 1-{len(state.images)}."
        )
    internal_image_index = raw_image_index - 1

    param = arguments.get("param")
    if param is None:
        param = {}
    if not isinstance(param, dict):
        raise ValueError(f"Tool '{tool_name}' expects param to be an object.")

    for key, value in arguments.items():
        if key in _RESERVED_TOP_LEVEL_KEYS:
            continue
        param.setdefault(key, value)

    # Translate ONLY whitelisted nested image-registry refs.
    # Do NOT use endswith("_index") because some operations expose internal
    # offsets (e.g. multi_background_subtraction's target_index) under param.*
    # that must stay 0-based.
    for key in _SINGLE_NESTED_IMAGE_REF_KEYS:
        if key in param and param[key] is not None:
            v = int(param[key])
            if not (1 <= v <= len(state.images)):
                raise ValueError(
                    f"Invalid {key} {v}. "
                    f"Valid range: 1-{len(state.images)}."
                )
            param[key] = v - 1

    return fn(
        state=state,
        image_index=internal_image_index,
        param=param,
        label=str(arguments.get("label", "")),
    )


def get_tool_names() -> List[str]:
    return list(TOOL_FUNCTIONS.keys())


__all__ = [
    "AtomicState",
    "build_atomic_tools_schema",
    "build_single_tools_schema",
    "execute_tool_call",
    "get_tool_names",
]
__all__.extend(sorted(fn.__name__ for fn in TOOL_FUNCTIONS.values()))
