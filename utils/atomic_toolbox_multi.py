from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from atomic_state import AtomicState

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False


class MultiToolInputError(ValueError):
    def __init__(self, error: str, image_sizes: Dict[str, Dict[str, Any]]):
        super().__init__(error)
        self.error = error
        self.image_sizes = image_sizes

def _open(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _require_cv2():
    if not HAS_CV2 or cv2 is None:
        raise ImportError("atomic_toolbox_multi requires OpenCV (`cv2`) for multi-image tool execution.")
    return cv2


def _load_cv_bgr(path: Path) -> np.ndarray:
    cv = _require_cv2()
    cv_img = cv.imread(str(path), cv.IMREAD_COLOR)
    if cv_img is None:
        raise ValueError(f"Failed to load image: {path}")
    return cv_img


def _normalize_to_uint8(cv_img: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(cv_img), nan=0.0, posinf=255.0, neginf=0.0)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    min_val = float(arr.min())
    max_val = float(arr.max())
    if min_val >= 0.0 and max_val <= 255.0:
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if max_val - min_val < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr - min_val) / (max_val - min_val)
    return np.clip(scaled * 255.0, 0.0, 255.0).astype(np.uint8)


def _clip_to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0), 0, 255).astype(np.uint8)


def _save_cv_image(cv_img: np.ndarray, out_path: Path) -> List[int]:
    cv = _require_cv2()
    cv_img = _normalize_to_uint8(cv_img)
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


def _parse_bgr_color(value, default=(0, 255, 0)):
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            b, g, r = [int(max(0, min(255, v))) for v in value]
            return (b, g, r)
        except (TypeError, ValueError):
            pass
    return tuple(default)


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() not in {"false", "0", "no", "off"}
    return bool(value)


def _as_gray(cv_img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)


def _as_gray_mask(cv_img: np.ndarray, expected_shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    gray = _as_gray(cv_img)
    if expected_shape is not None and gray.shape[:2] != expected_shape[:2]:
        raise MultiToolInputError(
            "Mask image size does not match expected size.",
            {
                "mask_image": {"size": [int(gray.shape[1]), int(gray.shape[0])]},
                "expected_image": {"size": [int(expected_shape[1]), int(expected_shape[0])]},
            },
        )
    return gray


def _ensure_same_shape(named_images: Sequence[Tuple[str, np.ndarray]]) -> Tuple[int, int]:
    if not named_images:
        raise ValueError("At least one image is required.")
    h0, w0 = named_images[0][1].shape[:2]
    image_sizes = {
        named_images[0][0]: {"size": [int(w0), int(h0)]},
    }
    for name, image in named_images[1:]:
        h, w = image.shape[:2]
        image_sizes[name] = {"size": [int(w), int(h)]}
        if (h, w) != (h0, w0):
            raise MultiToolInputError("All input images must share the same size.", image_sizes)
    return h0, w0


def _parse_point_list(value: Any, name: str, min_points: int) -> np.ndarray:
    pts = np.asarray(value, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < min_points:
        raise ValueError(f"{name} must be an array of shape Nx2 with at least {min_points} points.")
    return pts.reshape(-1, 1, 2)


def _resize_to_height(cv_img: np.ndarray, target_height: int) -> np.ndarray:
    h, w = cv_img.shape[:2]
    if h == target_height:
        return cv_img.copy()
    new_w = max(1, int(round(w * (target_height / float(h)))))
    return cv2.resize(cv_img, (new_w, target_height), interpolation=cv2.INTER_LINEAR)


def _resize_to_width(cv_img: np.ndarray, target_width: int) -> np.ndarray:
    h, w = cv_img.shape[:2]
    if w == target_width:
        return cv_img.copy()
    new_h = max(1, int(round(h * (target_width / float(w)))))
    return cv2.resize(cv_img, (target_width, new_h), interpolation=cv2.INTER_LINEAR)


def _pad_image(cv_img: np.ndarray, target_height: int, target_width: int, color: Tuple[int, int, int]) -> np.ndarray:
    h, w = cv_img.shape[:2]
    canvas = np.full((target_height, target_width, 3), color, dtype=np.uint8)
    canvas[:h, :w] = cv_img
    return canvas


def _compose_images(
    images: Sequence[np.ndarray],
    axis: str = "horizontal",
    resize_mode: str = "none",
    pad_value: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    if not images:
        raise ValueError("At least one image is required for concatenation.")
    axis = str(axis).lower()
    resize_mode = str(resize_mode).lower()
    prepared = [img.copy() for img in images]
    heights = [img.shape[0] for img in prepared]
    widths = [img.shape[1] for img in prepared]

    if axis == "horizontal":
        if resize_mode == "match_min_height":
            target_height = min(heights)
            prepared = [_resize_to_height(img, target_height) for img in prepared]
        elif resize_mode == "match_max_height":
            target_height = max(heights)
            prepared = [_resize_to_height(img, target_height) for img in prepared]
        elif resize_mode == "first_image":
            target_height = heights[0]
            prepared = [_resize_to_height(img, target_height) for img in prepared]
        elif resize_mode not in {"none", ""}:
            raise ValueError("For horizontal concat, resize_mode must be none, match_min_height, match_max_height, or first_image.")
        if resize_mode == "none":
            target_height = max(img.shape[0] for img in prepared)
            prepared = [_pad_image(img, target_height, img.shape[1], pad_value) for img in prepared]
        return cv2.hconcat(prepared)

    if axis == "vertical":
        if resize_mode == "match_min_width":
            target_width = min(widths)
            prepared = [_resize_to_width(img, target_width) for img in prepared]
        elif resize_mode == "match_max_width":
            target_width = max(widths)
            prepared = [_resize_to_width(img, target_width) for img in prepared]
        elif resize_mode == "first_image":
            target_width = widths[0]
            prepared = [_resize_to_width(img, target_width) for img in prepared]
        elif resize_mode not in {"none", ""}:
            raise ValueError("For vertical concat, resize_mode must be none, match_min_width, match_max_width, or first_image.")
        if resize_mode == "none":
            target_width = max(img.shape[1] for img in prepared)
            prepared = [_pad_image(img, img.shape[0], target_width, pad_value) for img in prepared]
        return cv2.vconcat(prepared)

    raise ValueError("axis must be 'horizontal' or 'vertical'.")


def _make_feature_detector(method: str, params: Dict[str, Any]):
    method = str(method).lower()
    max_features = int(params.get("max_features", 500) or 500)
    if method == "orb":
        scale_factor = float(params.get("scale_factor", 1.2) or 1.2)
        n_levels = int(params.get("n_levels", 8) or 8)
        return cv2.ORB_create(nfeatures=max_features, scaleFactor=scale_factor, nlevels=n_levels)
    if method == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise ValueError("SIFT is not available in this OpenCV build.")
        return cv2.SIFT_create(nfeatures=max_features)
    if method == "akaze":
        return cv2.AKAZE_create()
    if method == "brisk":
        return cv2.BRISK_create()
    raise ValueError("feature method must be one of: orb, sift, akaze, brisk.")


def _detect_and_compute(cv_img: np.ndarray, params: Dict[str, Any]) -> Tuple[str, Any, List[Any], Optional[np.ndarray]]:
    method = str(params.get("feature_method", "orb")).lower()
    detector = _make_feature_detector(method, params)
    gray = _as_gray(cv_img)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if keypoints is None:
        keypoints = []
    return method, detector, keypoints, descriptors


def _get_norm_type(feature_method: str, norm_name: Optional[str] = None) -> int:
    feature_method = str(feature_method).lower()
    if norm_name:
        mapping = {
            "hamming": cv2.NORM_HAMMING,
            "hamming2": cv2.NORM_HAMMING2,
            "l2": cv2.NORM_L2,
            "l1": cv2.NORM_L1,
        }
        if norm_name.lower() not in mapping:
            raise ValueError("norm_type must be one of: hamming, hamming2, l2, l1.")
        return mapping[norm_name.lower()]
    if feature_method in {"orb", "akaze", "brisk"}:
        return cv2.NORM_HAMMING
    return cv2.NORM_L2


def _make_matcher(feature_method: str, params: Dict[str, Any]):
    matcher_name = str(params.get("matcher", "bf")).lower()
    norm_name = params.get("norm_type")
    norm_type = _get_norm_type(feature_method, str(norm_name) if norm_name is not None else None)
    cross_check = _parse_bool(params.get("cross_check", False), False)

    if matcher_name == "bf":
        return matcher_name, cv2.BFMatcher(normType=norm_type, crossCheck=cross_check), norm_type

    if matcher_name == "flann":
        if feature_method in {"orb", "akaze", "brisk"}:
            index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
        else:
            index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        return matcher_name, cv2.FlannBasedMatcher(index_params, search_params), norm_type

    raise ValueError("matcher must be one of: bf, flann.")


def _prepare_descriptors_for_matcher(
    descriptors: Optional[np.ndarray],
    matcher_name: str,
    feature_method: str,
) -> Optional[np.ndarray]:
    if descriptors is None:
        return None
    if matcher_name == "flann" and feature_method not in {"orb", "akaze", "brisk"}:
        return descriptors.astype(np.float32)
    return descriptors


def _match_features(
    image_a: np.ndarray,
    image_b: np.ndarray,
    params: Dict[str, Any],
) -> Tuple[str, List[Any], List[Any], List[Any], Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    feature_method, _, keypoints_a, descriptors_a = _detect_and_compute(image_a, params)
    _, _, keypoints_b, descriptors_b = _detect_and_compute(image_b, params)
    if descriptors_a is None or descriptors_b is None or not keypoints_a or not keypoints_b:
        raise ValueError("Failed to compute descriptors for one or both images.")

    matcher_name, matcher, norm_type = _make_matcher(feature_method, params)
    descriptors_a = _prepare_descriptors_for_matcher(descriptors_a, matcher_name, feature_method)
    descriptors_b = _prepare_descriptors_for_matcher(descriptors_b, matcher_name, feature_method)

    match_mode = str(params.get("match_mode", "knn")).lower()
    ratio_test = float(params.get("ratio_test", 0.75) or 0.75)
    raw_matches = []
    good_matches = []

    if match_mode == "match":
        raw_matches = list(matcher.match(descriptors_a, descriptors_b))
        raw_matches.sort(key=lambda m: m.distance)
        good_matches = raw_matches
    elif match_mode == "knn":
        k = max(2, int(params.get("k", 2) or 2))
        raw_matches = list(matcher.knnMatch(descriptors_a, descriptors_b, k=k))
        for pair in raw_matches:
            if len(pair) < 2:
                continue
            m, n = pair[0], pair[1]
            if m.distance < ratio_test * n.distance:
                good_matches.append(m)
        good_matches.sort(key=lambda m: m.distance)
    else:
        raise ValueError("match_mode must be one of: match, knn.")

    info = {
        "feature_method": feature_method,
        "matcher": matcher_name,
        "norm_type": int(norm_type),
        "match_mode": match_mode,
        "keypoints_a": len(keypoints_a),
        "keypoints_b": len(keypoints_b),
        "raw_match_groups": len(raw_matches),
        "good_matches": len(good_matches),
        "ratio_test": ratio_test if match_mode == "knn" else None,
    }
    return feature_method, keypoints_a, keypoints_b, good_matches, descriptors_a, descriptors_b, info


def _boxes_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    area_a = float((xa2 - xa1) * (ya2 - ya1))
    area_b = float((xb2 - xb1) * (yb2 - yb1))
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0 else 0.0


def _draw_match_rectangles(
    canvas: np.ndarray,
    matches: Sequence[Dict[str, Any]],
    color: Tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    vis = canvas.copy()
    for idx, item in enumerate(matches):
        x1, y1, x2, y2 = item["box"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            f"{idx}:{item['score']:.3f}",
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


def _visualize_disparity(disparity: np.ndarray) -> np.ndarray:
    disp = disparity.copy()
    valid = np.isfinite(disp)
    if not valid.any():
        return np.zeros((*disp.shape[:2], 3), dtype=np.uint8)
    disp_vis = np.zeros_like(disp, dtype=np.float32)
    disp_vis[valid] = disp[valid]
    disp_vis = cv2.normalize(disp_vis, None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = np.clip(disp_vis, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)


def _multi_arithmetic(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    if "dtype" in params:
        raise ValueError("dtype is no longer supported for multi_arithmetic; outputs are clipped to uint8.")
    image_a = images["image_a"]
    image_b = images["image_b"]
    _ensure_same_shape([("image_a", image_a), ("image_b", image_b)])
    mode = str(params.get("mode", "add")).lower()
    scale = float(params.get("scale", 1.0) or 1.0)
    epsilon = float(params.get("epsilon", 1e-6) or 1e-6)
    image_a_calc = image_a.astype(np.float32)
    image_b_calc = image_b.astype(np.float32)

    if mode == "add":
        raw = image_a_calc + image_b_calc
    elif mode == "subtract":
        raw = image_a_calc - image_b_calc
    elif mode == "multiply":
        raw = (image_a_calc * image_b_calc / 255.0) * scale
    elif mode == "divide":
        denom = image_b_calc + epsilon
        raw = (image_a_calc / denom) * (255.0 * scale)
    else:
        raise ValueError("mode must be one of: add, subtract, multiply, divide.")
    result = _clip_to_uint8(raw)

    if "mask_image" in images:
        mask = _as_gray_mask(images["mask_image"], image_a.shape[:2])
        base = _clip_to_uint8(image_a)
        base[mask > 0] = result[mask > 0]
        result = base

    info = {
        "mode": mode,
        "size": [int(image_a.shape[1]), int(image_a.shape[0])],
        "scale": scale,
        "epsilon": epsilon if mode == "divide" else None,
        "mask_applied": "mask_image" in images,
    }
    return result, f"Applied multi-image arithmetic mode '{mode}'. INFO: {json.dumps(info)}"


def _multi_absdiff(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    image_a = images["image_a"]
    image_b = images["image_b"]
    _ensure_same_shape([("image_a", image_a), ("image_b", image_b)])
    diff = cv2.absdiff(image_a, image_b)
    threshold = params.get("threshold")
    output_format = str(params.get("output_format", "image")).lower()

    mask_pixels = 0
    if threshold is not None:
        thr = float(threshold)
        gray = _as_gray(diff)
        _, binary = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
        mask_pixels = int(np.count_nonzero(binary))
        if output_format == "mask":
            diff = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        elif output_format == "both":
            diff = _compose_images(
                [diff, cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)],
                axis="horizontal",
                resize_mode="match_min_height",
            )
        elif output_format != "image":
            raise ValueError("output_format must be one of: image, mask, both.")
    elif output_format != "image":
        raise ValueError("output_format must be 'image' when threshold is not provided.")

    info = {
        "size": [int(image_a.shape[1]), int(image_a.shape[0])],
        "threshold": float(threshold) if threshold is not None else None,
        "output_format": output_format,
        "mask_pixels": mask_pixels,
    }
    return diff, f"Computed absolute difference between two images. INFO: {json.dumps(info)}"


def _multi_reduce(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    if "dtype" in params:
        raise ValueError("dtype is no longer supported for multi_reduce; outputs are clipped to uint8.")
    stack = images["images"]
    if len(stack) < 2:
        raise ValueError("multi_reduce requires at least two images.")
    _ensure_same_shape([(f"image_{idx}", img) for idx, img in enumerate(stack)])
    mode = str(params.get("mode", "mean")).lower()
    round_output = _parse_bool(params.get("round_output", True), True)

    if mode == "mean":
        acc = np.zeros_like(stack[0], dtype=np.float32)
        for img in stack:
            acc += img.astype(np.float32)
        result = acc / float(len(stack))
        if round_output:
            result = np.round(result)
        result = _clip_to_uint8(result)
    elif mode == "min":
        result = stack[0].copy()
        for img in stack[1:]:
            result = cv2.min(result, img)
        result = _clip_to_uint8(result)
    elif mode == "max":
        result = stack[0].copy()
        for img in stack[1:]:
            result = cv2.max(result, img)
        result = _clip_to_uint8(result)
    else:
        raise ValueError("mode must be one of: mean, min, max.")

    info = {
        "mode": mode,
        "num_images": len(stack),
        "size": [int(stack[0].shape[1]), int(stack[0].shape[0])],
        "round_output": round_output,
    }
    return result, f"Reduced {len(stack)} images with mode '{mode}'. INFO: {json.dumps(info)}"


def _multi_bitwise(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    image_a = images["image_a"]
    mode = str(params.get("mode", "and")).lower()
    mask = _as_gray_mask(images["mask_image"], image_a.shape[:2]) if "mask_image" in images else None

    if mode == "not":
        result = cv2.bitwise_not(image_a, mask=mask)
    else:
        if "image_b" not in images:
            raise ValueError(f"mode '{mode}' requires image_b_index.")
        image_b = images["image_b"]
        _ensure_same_shape([("image_a", image_a), ("image_b", image_b)])
        if mode == "and":
            result = cv2.bitwise_and(image_a, image_b, mask=mask)
        elif mode == "or":
            result = cv2.bitwise_or(image_a, image_b, mask=mask)
        elif mode == "xor":
            result = cv2.bitwise_xor(image_a, image_b, mask=mask)
        else:
            raise ValueError("mode must be one of: and, or, xor, not.")

    info = {
        "mode": mode,
        "size": [int(image_a.shape[1]), int(image_a.shape[0])],
        "mask_applied": mask is not None,
    }
    return result, f"Applied bitwise mode '{mode}'. INFO: {json.dumps(info)}"


def _multi_copyto(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    source = images["source_image"]
    target = images["target_image"]
    mask = _as_gray_mask(images["mask_image"], source.shape[:2])
    _ensure_same_shape([("source_image", source), ("target_image", target), ("mask_image", images["mask_image"])])
    invert_mask = _parse_bool(params.get("invert_mask", False), False)
    output_mode = str(params.get("output_mode", "composite")).lower()

    if invert_mask:
        mask = cv2.bitwise_not(mask)

    if output_mode == "masked_source":
        result = cv2.bitwise_and(source, source, mask=mask)
    elif output_mode == "composite":
        result = target.copy()
        cv2.copyTo(source, mask, result)
    else:
        raise ValueError("output_mode must be one of: composite, masked_source.")

    info = {
        "output_mode": output_mode,
        "invert_mask": invert_mask,
        "mask_pixels": int(np.count_nonzero(mask)),
    }
    return result, f"Copied source image into target image using a mask. INFO: {json.dumps(info)}"


def _multi_addweighted(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    image_a = images["image_a"]
    image_b = images["image_b"]
    _ensure_same_shape([("image_a", image_a), ("image_b", image_b)])
    alpha = float(params.get("alpha", 0.5))
    beta = float(params.get("beta", 0.5))
    gamma = float(params.get("gamma", 0.0))
    result = cv2.addWeighted(image_a, alpha, image_b, beta, gamma)
    info = {"alpha": alpha, "beta": beta, "gamma": gamma}
    return result, f"Blended two images with addWeighted. INFO: {json.dumps(info)}"


def _multi_blendlinear(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    image_a = images["image_a"]
    image_b = images["image_b"]
    weight_a = images["weight_a_image"]
    weight_b = images["weight_b_image"]
    _ensure_same_shape(
        [
            ("image_a", image_a),
            ("image_b", image_b),
            ("weight_a_image", weight_a),
            ("weight_b_image", weight_b),
        ]
    )
    normalize_weights = _parse_bool(params.get("normalize_weights", True), True)
    wa = _as_gray(weight_a).astype(np.float32)
    wb = _as_gray(weight_b).astype(np.float32)
    if normalize_weights:
        denom = wa + wb
        wa = np.divide(wa, denom, out=np.zeros_like(wa), where=denom > 1e-6)
        wb = np.divide(wb, denom, out=np.zeros_like(wb), where=denom > 1e-6)
    else:
        wa = np.clip(wa / 255.0, 0.0, 1.0)
        wb = np.clip(wb / 255.0, 0.0, 1.0)
    result = cv2.blendLinear(image_a, image_b, wa, wb)
    info = {
        "normalize_weights": normalize_weights,
        "weight_a_range": [float(wa.min()), float(wa.max())],
        "weight_b_range": [float(wb.min()), float(wb.max())],
    }
    return result, f"Blended two images using per-pixel linear weights. INFO: {json.dumps(info)}"


def _multi_seamless_clone(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    source = images["source_image"]
    target = images["target_image"]
    mask = _as_gray_mask(images["mask_image"], source.shape[:2])
    center_x = int(params.get("center_x"))
    center_y = int(params.get("center_y"))
    clone_mode = str(params.get("clone_mode", "normal")).lower()
    mode_map = {
        "normal": cv2.NORMAL_CLONE,
        "mixed": cv2.MIXED_CLONE,
        "monochrome": cv2.MONOCHROME_TRANSFER,
    }
    if clone_mode not in mode_map:
        raise ValueError("clone_mode must be one of: normal, mixed, monochrome.")
    result = cv2.seamlessClone(source, target, mask, (center_x, center_y), mode_map[clone_mode])
    info = {"center": [center_x, center_y], "clone_mode": clone_mode, "mask_pixels": int(np.count_nonzero(mask))}
    return result, f"Applied seamlessClone. INFO: {json.dumps(info)}"


def _multi_concat(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    stack = images["images"]
    axis = str(params.get("axis", "horizontal")).lower()
    resize_mode = str(params.get("resize_mode", "none")).lower()
    pad_value = _parse_bgr_color(params.get("pad_value", (0, 0, 0)), (0, 0, 0))
    sizes_before = [[int(img.shape[1]), int(img.shape[0])] for img in stack]
    result = _compose_images(stack, axis=axis, resize_mode=resize_mode, pad_value=pad_value)
    info = {
        "axis": axis,
        "resize_mode": resize_mode,
        "pad_value": list(pad_value),
        "num_images": len(stack),
        "sizes_before": sizes_before,
        "size_after": [int(result.shape[1]), int(result.shape[0])],
    }
    return result, f"Concatenated {len(stack)} images along axis '{axis}'. INFO: {json.dumps(info)}"


def _multi_find_homography(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    source = images["source_image"]
    target = images["target_image"]
    src_points_value = params.get("src_points")
    dst_points_value = params.get("dst_points")

    if src_points_value is not None or dst_points_value is not None:
        if src_points_value is None or dst_points_value is None:
            raise ValueError("src_points and dst_points must be provided together.")
        src_points = _parse_point_list(src_points_value, "src_points", 4)
        dst_points = _parse_point_list(dst_points_value, "dst_points", 4)
        match_info = {"correspondence_source": "manual", "good_matches": int(src_points.shape[0])}
    else:
        _, keypoints_a, keypoints_b, matches, _, _, match_info = _match_features(source, target, params)
        if len(matches) < 4:
            raise ValueError("At least 4 good feature matches are required to estimate a homography.")
        src_points = np.float32([keypoints_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_points = np.float32([keypoints_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        match_info["correspondence_source"] = "features"

    method_name = str(params.get("method", "ransac")).lower()
    method_map = {"ransac": cv2.RANSAC, "lmeds": cv2.LMEDS, "rho": getattr(cv2, "RHO", cv2.RANSAC)}
    if method_name not in method_map:
        raise ValueError("method must be one of: ransac, lmeds, rho.")
    reproj = float(params.get("ransac_reproj_threshold", 3.0) or 3.0)
    max_iters = int(params.get("max_iters", 2000) or 2000)
    confidence = float(params.get("confidence", 0.995) or 0.995)
    matrix, mask = cv2.findHomography(src_points, dst_points, method_map[method_name], reproj, maxIters=max_iters, confidence=confidence)
    if matrix is None:
        raise ValueError("Failed to estimate a homography matrix.")

    warped = cv2.warpPerspective(source, matrix, (target.shape[1], target.shape[0]))
    overlay = cv2.addWeighted(warped, 0.5, target, 0.5, 0.0)
    corners = np.float32([[0, 0], [source.shape[1], 0], [source.shape[1], source.shape[0]], [0, source.shape[0]]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, matrix)
    cv2.polylines(overlay, [np.int32(projected)], True, (0, 255, 0), 2)

    info = {
        "method": method_name,
        "ransac_reproj_threshold": reproj,
        "max_iters": max_iters,
        "confidence": confidence,
        "matrix": matrix.tolist(),
        "inliers": int(mask.sum()) if mask is not None else None,
        **match_info,
    }
    return overlay, f"Estimated homography and warped source image to target view. INFO: {json.dumps(info)}"


def _multi_estimate_affine(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    source = images["source_image"]
    target = images["target_image"]
    src_points_value = params.get("src_points")
    dst_points_value = params.get("dst_points")

    if src_points_value is not None or dst_points_value is not None:
        if src_points_value is None or dst_points_value is None:
            raise ValueError("src_points and dst_points must be provided together.")
        src_points = _parse_point_list(src_points_value, "src_points", 3).reshape(-1, 2)
        dst_points = _parse_point_list(dst_points_value, "dst_points", 3).reshape(-1, 2)
        match_info = {"correspondence_source": "manual", "good_matches": int(src_points.shape[0])}
    else:
        _, keypoints_a, keypoints_b, matches, _, _, match_info = _match_features(source, target, params)
        if len(matches) < 3:
            raise ValueError("At least 3 good feature matches are required to estimate an affine transform.")
        src_points = np.float32([keypoints_a[m.queryIdx].pt for m in matches]).reshape(-1, 2)
        dst_points = np.float32([keypoints_b[m.trainIdx].pt for m in matches]).reshape(-1, 2)
        match_info["correspondence_source"] = "features"

    model = str(params.get("model", "partial")).lower()
    reproj = float(params.get("ransac_reproj_threshold", 3.0) or 3.0)
    max_iters = int(params.get("max_iters", 2000) or 2000)
    confidence = float(params.get("confidence", 0.99) or 0.99)
    if model == "partial":
        matrix, inliers = cv2.estimateAffinePartial2D(
            src_points,
            dst_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=reproj,
            maxIters=max_iters,
            confidence=confidence,
        )
    elif model == "full":
        matrix, inliers = cv2.estimateAffine2D(
            src_points,
            dst_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=reproj,
            maxIters=max_iters,
            confidence=confidence,
        )
    else:
        raise ValueError("model must be one of: partial, full.")
    if matrix is None:
        raise ValueError("Failed to estimate an affine transform.")

    warped = cv2.warpAffine(source, matrix, (target.shape[1], target.shape[0]))
    overlay = cv2.addWeighted(warped, 0.5, target, 0.5, 0.0)
    info = {
        "model": model,
        "ransac_reproj_threshold": reproj,
        "max_iters": max_iters,
        "confidence": confidence,
        "matrix": matrix.tolist(),
        "inliers": int(inliers.sum()) if inliers is not None else None,
        **match_info,
    }
    return overlay, f"Estimated affine transform and warped source image. INFO: {json.dumps(info)}"


def _multi_ecc_align(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    source = images["source_image"]
    target = images["target_image"]
    _ensure_same_shape([("source_image", source), ("target_image", target)])

    motion_model = str(params.get("motion_model", "affine")).lower()
    motion_map = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
        "homography": cv2.MOTION_HOMOGRAPHY,
    }
    if motion_model not in motion_map:
        raise ValueError("motion_model must be one of: translation, euclidean, affine, homography.")
    number_of_iterations = int(params.get("number_of_iterations", 100) or 100)
    epsilon = float(params.get("epsilon", 1e-6) or 1e-6)
    gauss_filt_size = int(params.get("gauss_filt_size", 5) or 5)
    warp_output = _parse_bool(params.get("warp_output", True), True)

    gray_target = _as_gray(target).astype(np.float32) / 255.0
    gray_source = _as_gray(source).astype(np.float32) / 255.0
    if motion_model == "homography":
        warp_matrix = np.eye(3, 3, dtype=np.float32)
    else:
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, number_of_iterations, epsilon)
    try:
        cc, warp_matrix = cv2.findTransformECC(
            gray_target,
            gray_source,
            warp_matrix,
            motion_map[motion_model],
            criteria,
            None,
            gauss_filt_size,
        )
    except cv2.error as exc:
        raise ValueError(f"ECC alignment failed: {exc}") from exc

    if motion_model == "homography":
        aligned = cv2.warpPerspective(
            source,
            warp_matrix,
            (target.shape[1], target.shape[0]),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        )
    else:
        aligned = cv2.warpAffine(
            source,
            warp_matrix,
            (target.shape[1], target.shape[0]),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        )
    result = cv2.addWeighted(aligned, 0.5, target, 0.5, 0.0) if warp_output else target.copy()
    info = {
        "motion_model": motion_model,
        "number_of_iterations": number_of_iterations,
        "epsilon": epsilon,
        "gauss_filt_size": gauss_filt_size,
        "correlation_coefficient": float(cc),
        "warp_matrix": warp_matrix.tolist(),
    }
    return result, f"Aligned source image to target with ECC. INFO: {json.dumps(info)}"


def _multi_phase_correlate(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    image_a = images["image_a"]
    image_b = images["image_b"]
    _ensure_same_shape([("image_a", image_a), ("image_b", image_b)])

    gray_a = _as_gray(image_a).astype(np.float32)
    gray_b = _as_gray(image_b).astype(np.float32)
    window_name = str(params.get("window", "hann")).lower()
    if window_name == "hann":
        window = cv2.createHanningWindow((gray_a.shape[1], gray_a.shape[0]), cv2.CV_32F)
        shift, response = cv2.phaseCorrelate(gray_a, gray_b, window)
    elif window_name == "none":
        shift, response = cv2.phaseCorrelate(gray_a, gray_b)
    else:
        raise ValueError("window must be one of: none, hann.")

    dx, dy = float(shift[0]), float(shift[1])
    translation = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(image_a, translation, (image_b.shape[1], image_b.shape[0]))
    overlay = cv2.addWeighted(shifted, 0.5, image_b, 0.5, 0.0)
    info = {
        "shift": [dx, dy],
        "window": window_name,
        "response": float(response),
        "return_response": _parse_bool(params.get("return_response", True), True),
    }
    return overlay, f"Estimated translational shift with phase correlation. INFO: {json.dumps(info)}"


def _multi_stitcher(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    stack = images["images"]
    if len(stack) < 2:
        raise ValueError("Stitcher requires at least two images.")
    mode_name = str(params.get("mode", "panorama")).lower()
    mode_map = {
        "panorama": cv2.Stitcher_PANORAMA,
        "scans": cv2.Stitcher_SCANS,
    }
    if mode_name not in mode_map:
        raise ValueError("mode must be one of: panorama, scans.")
    stitcher = cv2.Stitcher_create(mode_map[mode_name])
    pano_confidence_thresh = params.get("pano_confidence_thresh")
    if pano_confidence_thresh is not None and hasattr(stitcher, "setPanoConfidenceThresh"):
        stitcher.setPanoConfidenceThresh(float(pano_confidence_thresh))
    status, pano = stitcher.stitch(list(stack))
    if status != cv2.Stitcher_OK or pano is None:
        raise ValueError(f"Stitcher failed with status={status}.")
    info = {
        "mode": mode_name,
        "num_images": len(stack),
        "status": int(status),
        "pano_confidence_thresh": float(pano_confidence_thresh) if pano_confidence_thresh is not None else None,
    }
    return pano, f"Stitched {len(stack)} images into a panorama. INFO: {json.dumps(info)}"


def _multi_optical_flow(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    prev_image = images["prev_image"]
    next_image = images["next_image"]
    _ensure_same_shape([("prev_image", prev_image), ("next_image", next_image)])
    prev_gray = _as_gray(prev_image)
    next_gray = _as_gray(next_image)
    method = str(params.get("method", "farneback")).lower()
    win_size = int(params.get("win_size", 15) or 15)
    max_level = int(params.get("max_level", 3) or 3)

    if method == "farneback":
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            next_gray,
            None,
            pyr_scale=0.5,
            levels=max_level,
            winsize=win_size,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros_like(prev_image)
        hsv[..., 1] = 255
        hsv[..., 0] = np.uint8(ang * 180 / np.pi / 2)
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        info = {
            "method": method,
            "win_size": win_size,
            "max_level": max_level,
            "mean_magnitude": float(np.mean(mag)),
            "max_magnitude": float(np.max(mag)),
        }
        return vis, f"Computed dense optical flow with Farneback. INFO: {json.dumps(info)}"

    if method == "pyr_lk":
        points_value = params.get("points")
        if points_value is None:
            p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=7)
        else:
            p0 = np.asarray(points_value, dtype=np.float32).reshape(-1, 1, 2)
        if p0 is None or len(p0) == 0:
            raise ValueError("No points available for Lucas-Kanade optical flow.")
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            next_gray,
            p0,
            None,
            winSize=(win_size, win_size),
            maxLevel=max_level,
        )
        if p1 is None or st is None:
            raise ValueError("Lucas-Kanade optical flow failed to produce tracked points.")
        good_new = p1[st == 1]
        good_old = p0[st == 1]
        vis = next_image.copy()
        for new, old in zip(good_new, good_old):
            a, b = new.ravel()
            c, d = old.ravel()
            cv2.line(vis, (int(c), int(d)), (int(a), int(b)), (0, 255, 0), 2)
            cv2.circle(vis, (int(a), int(b)), 3, (0, 0, 255), -1)
        mean_track = float(np.mean(np.linalg.norm(good_new - good_old, axis=1))) if len(good_new) > 0 else 0.0
        info = {
            "method": method,
            "win_size": win_size,
            "max_level": max_level,
            "input_points": int(len(p0)),
            "tracked_points": int(len(good_new)),
            "mean_track_length": mean_track,
        }
        return vis, f"Computed sparse optical flow with Lucas-Kanade. INFO: {json.dumps(info)}"

    raise ValueError("method must be one of: farneback, pyr_lk.")


def _multi_background_subtraction(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    stack = images["images"]
    if len(stack) < 2:
        raise ValueError("Background subtraction requires at least two frames.")
    method = str(params.get("method", "mog2")).lower()
    detect_shadows = _parse_bool(params.get("detect_shadows", method == "mog2"), method == "mog2")
    history = params.get("history")

    if method == "mog2":
        kwargs: Dict[str, Any] = {"detectShadows": detect_shadows}
        if history is not None:
            kwargs["history"] = int(history)
        if params.get("var_threshold") is not None:
            kwargs["varThreshold"] = float(params["var_threshold"])
        subtractor = cv2.createBackgroundSubtractorMOG2(**kwargs)
    elif method == "knn":
        kwargs = {"detectShadows": detect_shadows}
        if history is not None:
            kwargs["history"] = int(history)
        if params.get("dist2_threshold") is not None:
            kwargs["dist2Threshold"] = float(params["dist2_threshold"])
        subtractor = cv2.createBackgroundSubtractorKNN(**kwargs)
    else:
        raise ValueError("method must be one of: mog2, knn.")

    masks = []
    frame_stats = []
    for idx, frame in enumerate(stack):
        mask = subtractor.apply(frame)
        masks.append(mask)
        frame_stats.append({"frame_index": idx, "foreground_pixels": int(np.count_nonzero(mask))})

    target_index_param = params.get("target_index")
    target_index = len(masks) - 1 if target_index_param is None else int(target_index_param)
    if target_index < 0 or target_index >= len(masks):
        raise ValueError(f"target_index {target_index} is out of range for {len(masks)} frames.")
    vis = cv2.cvtColor(masks[target_index], cv2.COLOR_GRAY2BGR)
    info = {
        "method": method,
        "num_frames": len(stack),
        "target_index": target_index,
        "detect_shadows": detect_shadows,
        "frame_stats": frame_stats,
    }
    return vis, f"Computed background subtraction masks. INFO: {json.dumps(info)}"


def _multi_template_match(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    image = images["image"]
    template = images["template_image"]
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        raise ValueError("template_image must not be larger than image.")

    method_name = str(params.get("method", "ccoeff_normed")).lower()
    method_map = {
        "sqdiff": cv2.TM_SQDIFF,
        "sqdiff_normed": cv2.TM_SQDIFF_NORMED,
        "ccorr": cv2.TM_CCORR,
        "ccorr_normed": cv2.TM_CCORR_NORMED,
        "ccoeff": cv2.TM_CCOEFF,
        "ccoeff_normed": cv2.TM_CCOEFF_NORMED,
    }
    if method_name not in method_map:
        raise ValueError("method must be one of: sqdiff, sqdiff_normed, ccorr, ccorr_normed, ccoeff, ccoeff_normed.")
    mask = _as_gray_mask(images["mask_image"], template.shape[:2]) if "mask_image" in images else None

    try:
        result_map = cv2.matchTemplate(image, template, method_map[method_name], mask=mask)
    except cv2.error as exc:
        raise ValueError(f"template mask is incompatible with cv2.matchTemplate: {exc}") from exc

    top_k = max(1, int(params.get("top_k", 1) or 1))
    score_threshold = params.get("score_threshold")
    flat = result_map.reshape(-1)
    order = np.argsort(flat)
    higher_better = not method_name.startswith("sqdiff")
    if higher_better:
        order = order[::-1]

    h_t, w_t = template.shape[:2]
    matches: List[Dict[str, Any]] = []
    for flat_idx in order:
        y, x = divmod(int(flat_idx), result_map.shape[1])
        score = float(result_map[y, x])
        if score_threshold is not None:
            threshold_value = float(score_threshold)
            if higher_better and score < threshold_value:
                break
            if not higher_better and score > threshold_value:
                break
        box = (int(x), int(y), int(x + w_t), int(y + h_t))
        if any(_boxes_iou(box, item["box"]) > 0.3 for item in matches):
            continue
        matches.append({"score": score, "box": box})
        if len(matches) >= top_k:
            break

    if not matches:
        raise ValueError("No template matches satisfied the selection criteria.")

    vis = _draw_match_rectangles(image, matches)
    info = {
        "method": method_name,
        "top_k": top_k,
        "score_threshold": float(score_threshold) if score_threshold is not None else None,
        "matches": [
            {
                "score": item["score"],
                "top_left": [item["box"][0], item["box"][1]],
                "bottom_right": [item["box"][2], item["box"][3]],
            }
            for item in matches
        ],
        "template_size": [int(w_t), int(h_t)],
    }
    return vis, f"Matched template inside the search image. INFO: {json.dumps(info)}"


def _multi_feature_describe(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    stack = images["images"]
    if not stack:
        raise ValueError("feature_describe requires at least one image.")
    annotated = []
    per_image_info = []
    params = dict(params)
    method = str(params.get("method", "orb")).lower()
    params["feature_method"] = method
    for idx, image in enumerate(stack):
        method_name, _, keypoints, descriptors = _detect_and_compute(image, params)
        flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS if method_name == "sift" else 0
        vis = cv2.drawKeypoints(image, keypoints, None, color=(0, 255, 0), flags=flags)
        coords = [[int(k.pt[0]), int(k.pt[1])] for k in keypoints[: min(len(keypoints), 20)]]
        cv2.putText(vis, f"{idx}: {len(keypoints)} kps", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        annotated.append(vis)
        per_image_info.append(
            {
                "image_offset": idx,
                "method": method_name,
                "keypoints": len(keypoints),
                "descriptor_shape": list(descriptors.shape) if descriptors is not None else None,
                "sample_points": coords,
            }
        )
    composite = annotated[0] if len(annotated) == 1 else _compose_images(annotated, axis="horizontal", resize_mode="match_min_height")
    info = {"method": method, "num_images": len(stack), "images": per_image_info}
    return composite, f"Detected and described local features. INFO: {json.dumps(info)}"


def _multi_descriptor_match(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    image_a = images["image_a"]
    image_b = images["image_b"]
    feature_method, keypoints_a, keypoints_b, good_matches, _, _, info = _match_features(image_a, image_b, params)
    if not good_matches:
        raise ValueError("No good descriptor matches were found.")
    max_draw = min(len(good_matches), 50)
    vis = cv2.drawMatches(
        image_a,
        keypoints_a,
        image_b,
        keypoints_b,
        good_matches[:max_draw],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    info.update(
        {
            "feature_method": feature_method,
            "drawn_matches": max_draw,
            "sample_distances": [float(m.distance) for m in good_matches[: min(10, len(good_matches))]],
        }
    )
    return vis, f"Matched local descriptors between two images. INFO: {json.dumps(info)}"


def _multi_stereo_disparity(images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    left = images["left_image"]
    right = images["right_image"]
    _ensure_same_shape([("left_image", left), ("right_image", right)])
    gray_left = _as_gray(left)
    gray_right = _as_gray(right)
    method = str(params.get("method", "sgbm")).lower()
    min_disparity = int(params.get("min_disparity", 0) or 0)
    num_disparities = int(params.get("num_disparities", 64) or 64)
    if num_disparities <= 0 or num_disparities % 16 != 0:
        raise ValueError("num_disparities must be a positive multiple of 16.")
    block_size = int(params.get("block_size", 7) or 7)
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    if block_size % 2 == 0:
        block_size += 1

    if method == "bm":
        stereo = cv2.StereoBM_create(numDisparities=num_disparities, blockSize=block_size)
        stereo.setMinDisparity(min_disparity)
        if params.get("uniqueness_ratio") is not None:
            stereo.setUniquenessRatio(int(params["uniqueness_ratio"]))
        if params.get("speckle_window_size") is not None:
            stereo.setSpeckleWindowSize(int(params["speckle_window_size"]))
        if params.get("speckle_range") is not None:
            stereo.setSpeckleRange(int(params["speckle_range"]))
        disparity = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0
    elif method == "sgbm":
        stereo = cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * 3 * block_size * block_size,
            P2=32 * 3 * block_size * block_size,
            uniquenessRatio=int(params.get("uniqueness_ratio", 10) or 10),
            speckleWindowSize=int(params.get("speckle_window_size", 0) or 0),
            speckleRange=int(params.get("speckle_range", 0) or 0),
        )
        disparity = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0
    else:
        raise ValueError("method must be one of: bm, sgbm.")

    valid = np.isfinite(disparity)
    vis = _visualize_disparity(disparity)
    info = {
        "method": method,
        "min_disparity": min_disparity,
        "num_disparities": num_disparities,
        "block_size": block_size,
        "valid_ratio": float(valid.mean()) if valid.size else 0.0,
        "disparity_range": [float(np.nanmin(disparity)), float(np.nanmax(disparity))] if valid.any() else None,
    }
    return vis, f"Computed stereo disparity map. INFO: {json.dumps(info)}"


def _apply_multi_op(op_name: str, images: Dict[str, Any], params: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    op_name = op_name.lower()
    if op_name == "arithmetic":
        return _multi_arithmetic(images, params)
    if op_name == "absdiff":
        return _multi_absdiff(images, params)
    if op_name == "reduce":
        return _multi_reduce(images, params)
    if op_name == "bitwise":
        return _multi_bitwise(images, params)
    if op_name == "copyto":
        return _multi_copyto(images, params)
    if op_name == "addweighted":
        return _multi_addweighted(images, params)
    if op_name == "blendlinear":
        return _multi_blendlinear(images, params)
    if op_name == "seamless_clone":
        return _multi_seamless_clone(images, params)
    if op_name == "concat":
        return _multi_concat(images, params)
    if op_name == "find_homography":
        return _multi_find_homography(images, params)
    if op_name == "estimate_affine":
        return _multi_estimate_affine(images, params)
    if op_name == "ecc_align":
        return _multi_ecc_align(images, params)
    if op_name == "phase_correlate":
        return _multi_phase_correlate(images, params)
    if op_name == "stitcher":
        return _multi_stitcher(images, params)
    if op_name == "optical_flow":
        return _multi_optical_flow(images, params)
    if op_name == "background_subtraction":
        return _multi_background_subtraction(images, params)
    if op_name == "template_match":
        return _multi_template_match(images, params)
    if op_name == "feature_describe":
        return _multi_feature_describe(images, params)
    if op_name == "descriptor_match":
        return _multi_descriptor_match(images, params)
    if op_name == "stereo_disparity":
        return _multi_stereo_disparity(images, params)
    raise ValueError(f"Unsupported multi-image operation '{op_name}'.")


def _resolve_multi_inputs(state: AtomicState, input_indices: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    resolved_images: Dict[str, Any] = {}
    resolved_indices: Dict[str, Any] = {}
    for key, value in input_indices.items():
        if value is None:
            continue
        if key == "image_indices":
            indices = [int(v) for v in value]
            if not indices:
                raise ValueError("image_indices must contain at least one image index.")
            resolved_indices[key] = indices
            resolved_images["images"] = [_load_cv_bgr(state.get_image(idx)) for idx in indices]
            continue
        if key.endswith("_index"):
            idx = int(value)
            resolved_indices[key] = idx
            resolved_images[key.removesuffix("_index")] = _load_cv_bgr(state.get_image(idx))
            continue
        raise ValueError(f"Unsupported input argument '{key}'.")
    return resolved_images, resolved_indices


def _build_image_sizes_payload(
    resolved_images: Dict[str, Any],
    resolved_indices: Dict[str, Any],
    fallback_image_sizes: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    payload: Dict[str, Dict[str, Any]] = {}

    for key, info in (fallback_image_sizes or {}).items():
        payload[key] = dict(info)

    for key, value in resolved_indices.items():
        if key == "image_indices":
            images = resolved_images.get("images") or []
            for idx, image_index in enumerate(value):
                if idx < len(images):
                    img = images[idx]
                    h, w = img.shape[:2]
                    payload[f"image_indices[{idx}]"] = {"index": int(image_index) + 1, "size": [int(w), int(h)]}
            continue

        image_name = key.removesuffix("_index")
        img = resolved_images.get(image_name)
        if isinstance(img, np.ndarray):
            h, w = img.shape[:2]
            payload[key] = {"index": int(value) + 1, "size": [int(w), int(h)]}

    for key, info in payload.items():
        if "index" not in info:
            lookup_key = f"{key}_index"
            if lookup_key in resolved_indices and lookup_key != "image_indices":
                info["index"] = int(resolved_indices[lookup_key]) + 1

    return payload


def _to_1based(v):
    if isinstance(v, int):
        return v + 1
    if isinstance(v, list):
        return [x + 1 for x in v]
    return v


def _execute_multi_tool(
    state: AtomicState,
    tool_name: str,
    input_indices: Dict[str, Any],
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    _require_cv2()
    op_name = tool_name.removeprefix("multi_")
    resolved_param = copy.deepcopy(param or {})
    resolved_images, resolved_indices = _resolve_multi_inputs(state, input_indices)
    try:
        processed_img, message = _apply_multi_op(op_name, resolved_images, resolved_param)
    except MultiToolInputError as exc:
        exc.image_sizes = _build_image_sizes_payload(
            resolved_images,
            resolved_indices,
            fallback_image_sizes=exc.image_sizes,
        )
        raise

    display_indices = {k: _to_1based(v) for k, v in resolved_indices.items()}

    out_path = state.next_out()
    size = _save_cv_image(processed_img, out_path)
    new_index = state.add_image(out_path, label or f"{tool_name} from {display_indices}")
    clean_message, info = _split_message_info(message)

    return {
        "ok": "true",
        "tool_name": tool_name,
        "op": op_name,
        "input_image_indices": display_indices,
        "new_image_index": new_index + 1,
        "output_path": str(out_path),
        "label": label,
        "param": resolved_param,
        "message": clean_message,
        "info": info,
        "size": size,
    }


def tool_multi_arithmetic(
    state: AtomicState,
    image_a_index: int,
    image_b_index: int,
    mask_image_index: Optional[int] = None,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_arithmetic",
        {
            "image_a_index": image_a_index,
            "image_b_index": image_b_index,
            "mask_image_index": mask_image_index,
        },
        param=param,
        label=label,
    )


def tool_multi_absdiff(
    state: AtomicState,
    image_a_index: int,
    image_b_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_absdiff",
        {"image_a_index": image_a_index, "image_b_index": image_b_index},
        param=param,
        label=label,
    )


def tool_multi_reduce(
    state: AtomicState,
    image_indices: List[int],
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_reduce",
        {"image_indices": image_indices},
        param=param,
        label=label,
    )


def tool_multi_bitwise(
    state: AtomicState,
    image_a_index: int,
    image_b_index: Optional[int] = None,
    mask_image_index: Optional[int] = None,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_bitwise",
        {
            "image_a_index": image_a_index,
            "image_b_index": image_b_index,
            "mask_image_index": mask_image_index,
        },
        param=param,
        label=label,
    )


def tool_multi_copyto(
    state: AtomicState,
    source_image_index: int,
    target_image_index: int,
    mask_image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_copyto",
        {
            "source_image_index": source_image_index,
            "target_image_index": target_image_index,
            "mask_image_index": mask_image_index,
        },
        param=param,
        label=label,
    )


def tool_multi_addweighted(
    state: AtomicState,
    image_a_index: int,
    image_b_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_addweighted",
        {"image_a_index": image_a_index, "image_b_index": image_b_index},
        param=param,
        label=label,
    )


def tool_multi_blendlinear(
    state: AtomicState,
    image_a_index: int,
    image_b_index: int,
    weight_a_image_index: int,
    weight_b_image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_blendlinear",
        {
            "image_a_index": image_a_index,
            "image_b_index": image_b_index,
            "weight_a_image_index": weight_a_image_index,
            "weight_b_image_index": weight_b_image_index,
        },
        param=param,
        label=label,
    )


def tool_multi_seamless_clone(
    state: AtomicState,
    source_image_index: int,
    target_image_index: int,
    mask_image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_seamless_clone",
        {
            "source_image_index": source_image_index,
            "target_image_index": target_image_index,
            "mask_image_index": mask_image_index,
        },
        param=param,
        label=label,
    )


def tool_multi_concat(
    state: AtomicState,
    image_indices: List[int],
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_concat",
        {"image_indices": image_indices},
        param=param,
        label=label,
    )


def tool_multi_find_homography(
    state: AtomicState,
    source_image_index: int,
    target_image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_find_homography",
        {"source_image_index": source_image_index, "target_image_index": target_image_index},
        param=param,
        label=label,
    )


def tool_multi_estimate_affine(
    state: AtomicState,
    source_image_index: int,
    target_image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_estimate_affine",
        {"source_image_index": source_image_index, "target_image_index": target_image_index},
        param=param,
        label=label,
    )


def tool_multi_ecc_align(
    state: AtomicState,
    source_image_index: int,
    target_image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_ecc_align",
        {"source_image_index": source_image_index, "target_image_index": target_image_index},
        param=param,
        label=label,
    )


def tool_multi_phase_correlate(
    state: AtomicState,
    image_a_index: int,
    image_b_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_phase_correlate",
        {"image_a_index": image_a_index, "image_b_index": image_b_index},
        param=param,
        label=label,
    )


def tool_multi_stitcher(
    state: AtomicState,
    image_indices: List[int],
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_stitcher",
        {"image_indices": image_indices},
        param=param,
        label=label,
    )


def tool_multi_optical_flow(
    state: AtomicState,
    prev_image_index: int,
    next_image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_optical_flow",
        {"prev_image_index": prev_image_index, "next_image_index": next_image_index},
        param=param,
        label=label,
    )


def tool_multi_background_subtraction(
    state: AtomicState,
    image_indices: List[int],
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_background_subtraction",
        {"image_indices": image_indices},
        param=param,
        label=label,
    )


def tool_multi_template_match(
    state: AtomicState,
    image_index: int,
    template_image_index: int,
    mask_image_index: Optional[int] = None,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_template_match",
        {
            "image_index": image_index,
            "template_image_index": template_image_index,
            "mask_image_index": mask_image_index,
        },
        param=param,
        label=label,
    )


def tool_multi_feature_describe(
    state: AtomicState,
    image_indices: List[int],
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_feature_describe",
        {"image_indices": image_indices},
        param=param,
        label=label,
    )


def tool_multi_descriptor_match(
    state: AtomicState,
    image_a_index: int,
    image_b_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_descriptor_match",
        {"image_a_index": image_a_index, "image_b_index": image_b_index},
        param=param,
        label=label,
    )


def tool_multi_stereo_disparity(
    state: AtomicState,
    left_image_index: int,
    right_image_index: int,
    param: Optional[Dict[str, Any]] = None,
    label: str = "",
) -> Dict[str, Any]:
    return _execute_multi_tool(
        state,
        "multi_stereo_disparity",
        {"left_image_index": left_image_index, "right_image_index": right_image_index},
        param=param,
        label=label,
    )


TOOL_FUNCTIONS = {
    "multi_arithmetic": tool_multi_arithmetic,
    "multi_absdiff": tool_multi_absdiff,
    "multi_reduce": tool_multi_reduce,
    "multi_bitwise": tool_multi_bitwise,
    "multi_copyto": tool_multi_copyto,
    "multi_addweighted": tool_multi_addweighted,
    "multi_blendlinear": tool_multi_blendlinear,
    "multi_seamless_clone": tool_multi_seamless_clone,
    "multi_concat": tool_multi_concat,
    "multi_find_homography": tool_multi_find_homography,
    "multi_estimate_affine": tool_multi_estimate_affine,
    "multi_ecc_align": tool_multi_ecc_align,
    "multi_phase_correlate": tool_multi_phase_correlate,
    "multi_stitcher": tool_multi_stitcher,
    "multi_optical_flow": tool_multi_optical_flow,
    "multi_background_subtraction": tool_multi_background_subtraction,
    "multi_template_match": tool_multi_template_match,
    "multi_feature_describe": tool_multi_feature_describe,
    "multi_descriptor_match": tool_multi_descriptor_match,
    "multi_stereo_disparity": tool_multi_stereo_disparity,
}


def _image_index_param(role: str) -> Dict[str, Any]:
    return {
        "type": "integer",
        "minimum": 1,
        "description": (
            f"{role}. 1-based index into the current image registry "
            f"(originals are 1..N in input order; tool-generated images "
            f"are appended starting from N+1)."
        ),
        "x-image-registry-ref": True,
    }


def _image_indices_param(role: str, min_items: int = 1) -> Dict[str, Any]:
    return {
        "type": "array",
        "items": {"type": "integer", "minimum": 1},
        "minItems": min_items,
        "description": (
            f"{role}. 1-based indices into the current image registry."
        ),
        "x-image-registry-ref": True,
    }


LABEL_PARAM: Dict[str, Any] = {
    "type": "string",
    "description": "Optional description for why this tool call is being made.",
}


def _param_schema(properties: Dict[str, Any], required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or []}


def _tool_spec(
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: List[str],
) -> Dict[str, Any]:
    props = copy.deepcopy(properties)
    props["label"] = copy.deepcopy(LABEL_PARAM)
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": props,
            "required": _normalize_required(required),
        },
    }


MULTI_TOOL_SPECS = [
    _tool_spec(
        "multi_arithmetic",
        "Applies pairwise pixel-wise arithmetic to two aligned images. Supports add, subtract, multiply, and divide.",
        {
            "image_a_index": _image_index_param("Index of the first input image"),
            "image_b_index": _image_index_param("Index of the second input image"),
            "mask_image_index": _image_index_param("Optional mask image index restricting where the arithmetic operation is applied"),
            "param": _param_schema(
                {
                    "mode": {"type": "string", "description": "Pixel-wise arithmetic operation: 'add' sums aligned pixels, 'subtract' highlights signed differences, 'multiply' emphasizes shared bright structure, and 'divide' visualizes relative ratios."},
                    "scale": {"type": "number", "description": "Global multiplier applied to multiply/divide outputs. Increase to make weak results more visible; default: 1.0."},
                    "epsilon": {"type": "number", "description": "Small constant added to the denominator in divide mode to avoid division by zero. Default: 1e-6."},
                },
                ["mode"],
            ),
        },
        ["image_a_index", "image_b_index", "param"],
    ),
    _tool_spec(
        "multi_absdiff",
        "Computes the absolute per-pixel difference between two aligned images using cv2.absdiff.",
        {
            "image_a_index": _image_index_param("Index of the first input image"),
            "image_b_index": _image_index_param("Index of the second input image"),
            "param": _param_schema(
                {
                    "threshold": {"type": "number", "description": "Optional grayscale difference cutoff for producing a binary change mask. Pixels with absolute difference above this value become foreground."},
                    "output_format": {"type": "string", "description": "Output format when threshold is provided: 'image' returns the absolute-difference image, 'mask' returns the binary change mask, and 'both' concatenates both views. Default: 'image'."},
                }
            ),
        },
        ["image_a_index", "image_b_index"],
    ),
    _tool_spec(
        "multi_reduce",
        "Aggregates multiple aligned images by reducing them pixel-wise. Supports mean, min, and max.",
        {
            "image_indices": _image_indices_param("Ordered list of input image indices", 2),
            "param": _param_schema(
                {
                    "mode": {"type": "string", "description": "Pixel-wise reduction across aligned images. 'mean' averages frames, 'min' keeps the darkest value, and 'max' keeps the brightest value."},
                    "round_output": {"type": "boolean", "description": "Whether to round averaged values before clipping to uint8. Default: true."},
                },
                ["mode"],
            ),
        },
        ["image_indices", "param"],
    ),
    _tool_spec(
        "multi_bitwise",
        "Applies pixel-wise logical operations to images or masks. Supports and, or, xor, and not.",
        {
            "image_a_index": _image_index_param("Index of the first input image or mask"),
            "image_b_index": _image_index_param("Second input image or mask index. Required for mode='and'/'or'/'xor'; can be omitted only when mode='not'"),
            "mask_image_index": _image_index_param("Optional extra mask image index applied during the logical operation"),
            "param": _param_schema({"mode": {"type": "string", "description": "Logical operation to apply pixel-wise. 'and' keeps overlap, 'or' combines regions, 'xor' highlights non-overlap, and 'not' inverts image_a without using image_b."}}, ["mode"]),
        },
        ["image_a_index", "param"],
    ),
    _tool_spec(
        "multi_copyto",
        "Copies pixels from a source image into a target image under a binary mask using cv2.copyTo or equivalent compositing logic.",
        {
            "source_image_index": _image_index_param("Index of the source image"),
            "target_image_index": _image_index_param("Index of the target image"),
            "mask_image_index": _image_index_param("Index of the binary or grayscale mask image"),
            "param": _param_schema(
                {
                    "invert_mask": {"type": "boolean", "description": "Invert the mask before compositing. Use true when the mask marks the area to keep from the target rather than the source. Default: false."},
                    "output_mode": {"type": "string", "description": "Output style: 'composite' copies source pixels into target under the mask; 'masked_source' returns only the masked source region on a dark background. Default: 'composite'."},
                }
            ),
        },
        ["source_image_index", "target_image_index", "mask_image_index"],
    ),
    _tool_spec(
        "multi_addweighted",
        "Blends two aligned images using cv2.addWeighted.",
        {
            "image_a_index": _image_index_param("Index of the first input image"),
            "image_b_index": _image_index_param("Index of the second input image"),
            "param": _param_schema(
                {
                    "alpha": {"type": "number", "description": "Blend weight for image_a. Higher values make image_a more visible in the weighted sum."},
                    "beta": {"type": "number", "description": "Blend weight for image_b. Higher values make image_b more visible in the weighted sum."},
                    "gamma": {"type": "number", "description": "Scalar brightness bias added after alpha*image_a + beta*image_b. Positive values brighten the blend; default: 0.0."},
                },
                ["alpha", "beta"],
            ),
        },
        ["image_a_index", "image_b_index", "param"],
    ),
    _tool_spec(
        "multi_blendlinear",
        "Blends two images with per-pixel weight maps using cv2.blendLinear.",
        {
            "image_a_index": _image_index_param("Index of the first input image"),
            "image_b_index": _image_index_param("Index of the second input image"),
            "weight_a_image_index": _image_index_param("Index of the weight map for image_a"),
            "weight_b_image_index": _image_index_param("Index of the weight map for image_b"),
            "param": _param_schema(
                {"normalize_weights": {"type": "boolean", "description": "Normalize the two grayscale weight maps so they sum to 1 per pixel before blending. Default: true; set false when maps already encode 0-255 weights."}}
            ),
        },
        ["image_a_index", "image_b_index", "weight_a_image_index", "weight_b_image_index"],
    ),
    _tool_spec(
        "multi_seamless_clone",
        "Performs Poisson-style seamless compositing using cv2.seamlessClone.",
        {
            "source_image_index": _image_index_param("Index of the source image"),
            "target_image_index": _image_index_param("Index of the target image"),
            "mask_image_index": _image_index_param("Index of the binary mask for the source region"),
            "param": _param_schema(
                {
                    "center_x": {"type": "integer", "description": "X coordinate in the target image where the center of the masked source region should be placed."},
                    "center_y": {"type": "integer", "description": "Y coordinate in the target image where the center of the masked source region should be placed."},
                    "clone_mode": {"type": "string", "description": "SeamlessClone mode. 'normal' preserves source appearance, 'mixed' favors stronger gradients from either image, and 'monochrome' transfers intensity structure. Default: 'normal'."},
                },
                ["center_x", "center_y"],
            ),
        },
        ["source_image_index", "target_image_index", "mask_image_index", "param"],
    ),
    _tool_spec(
        "multi_concat",
        "Concatenates multiple images along one axis for visualization or report layout.",
        {
            "image_indices": _image_indices_param("Ordered list of image indices to concatenate", 2),
            "param": _param_schema(
                {
                    "axis": {"type": "string", "enum": ["horizontal", "vertical"], "default": "horizontal", "description": "Concatenation direction. 'horizontal' places images left-to-right; 'vertical' stacks images top-to-bottom. Default: 'horizontal'."},
                    "resize_mode": {
                        "type": "string",
                        "enum": ["none", "match_min_height", "match_max_height", "match_min_width", "match_max_width", "first_image"],
                        "default": "none",
                        "description": (
                            "Resize strategy before concatenation. Default: 'none'. "
                            "For horizontal concat use 'none|match_min_height|match_max_height|first_image'; "
                            "for vertical concat use 'none|match_min_width|match_max_width|first_image'."
                        ),
                    },
                    "pad_value": {"type": "array", "items": {"type": "number"}, "description": "Padding color as [B, G, R] used when resize_mode='none' and image sizes do not match along the cross-axis. Default: black."},
                },
                ["axis"],
            ),
        },
        ["image_indices", "param"],
    ),
    _tool_spec(
        "multi_find_homography",
        "Estimates a projective transform between two images using cv2.findHomography. If src_points/dst_points are omitted, the tool automatically detects local features and matches them to build correspondences before fitting the homography.",
        {
            "source_image_index": _image_index_param("Index of the source image"),
            "target_image_index": _image_index_param("Index of the target image"),
            "param": _param_schema(
                {
                    "src_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Optional manually supplied source-image correspondence points as [[x, y], ...]. Provide together with dst_points; at least 4 points are required for homography."},
                    "dst_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Optional manually supplied target-image correspondence points as [[x, y], ...], matching src_points order."},
                    "method": {"type": "string", "description": "Robust homography estimator. 'ransac' is the default for outlier rejection, 'lmeds' uses least median of squares, and 'rho' is a RANSAC variant when available."},
                    "ransac_reproj_threshold": {"type": "number", "description": "Maximum reprojection error in pixels for a correspondence to count as an inlier. Lower values are stricter; default: 3.0."},
                    "max_iters": {"type": "integer", "default": 2000, "description": "Maximum robust-estimation iterations. Increase for difficult matches with many outliers at extra cost. Default: 2000."},
                    "confidence": {"type": "number", "description": "Desired probability that the estimated transform is based on an outlier-free sample. Higher values can require more iterations. Default: 0.995."},
                    "feature_method": {
                        "type": "string",
                        "enum": ["orb", "sift", "akaze", "brisk"],
                        "default": "orb",
                        "description": "Feature extractor used to build correspondences when src_points/dst_points are not provided. ORB is fast; SIFT is often more distinctive when available. Default: 'orb'.",
                    },
                    "matcher": {
                        "type": "string",
                        "enum": ["bf", "flann"],
                        "default": "bf",
                        "description": "Descriptor matcher backend used for automatic correspondences. 'bf' is simple brute-force matching; 'flann' can be faster for larger descriptor sets. Default: 'bf'.",
                    },
                    "match_mode": {
                        "type": "string",
                        "enum": ["match", "knn"],
                        "default": "knn",
                        "description": "Descriptor match selection mode. 'knn' enables Lowe ratio filtering for fewer false matches; 'match' keeps nearest-neighbor matches directly. Default: 'knn'.",
                    },
                    "ratio_test": {"type": "number", "description": "Lowe ratio threshold for KNN matching. Lower values are stricter and keep fewer but cleaner matches. Default: 0.75."},
                }
            ),
        },
        ["source_image_index", "target_image_index"],
    ),
    _tool_spec(
        "multi_estimate_affine",
        "Estimates a 2D affine transform between two images using cv2.estimateAffine2D or cv2.estimateAffinePartial2D. If src_points/dst_points are omitted, the tool automatically detects local features and matches them to build correspondences before fitting the affine transform.",
        {
            "source_image_index": _image_index_param("Index of the source image"),
            "target_image_index": _image_index_param("Index of the target image"),
            "param": _param_schema(
                {
                    "src_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Optional manually supplied source-image correspondence points as [[x, y], ...]. Provide together with dst_points; at least 3 points are required for affine estimation."},
                    "dst_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Optional manually supplied target-image correspondence points as [[x, y], ...], matching src_points order."},
                    "model": {"type": "string", "description": "Affine model type. 'partial' estimates translation, rotation, scale, and limited shear; 'full' estimates a full 2D affine transform. Default: 'partial'."},
                    "ransac_reproj_threshold": {"type": "number", "description": "Maximum reprojection error in pixels for a correspondence to count as an inlier. Lower values are stricter; default: 3.0."},
                    "max_iters": {"type": "integer", "default": 2000, "description": "Maximum robust-estimation iterations. Increase for difficult matches with many outliers at extra cost. Default: 2000."},
                    "confidence": {"type": "number", "description": "Desired probability that the estimated affine transform is based on an outlier-free sample. Default: 0.99."},
                    "feature_method": {
                        "type": "string",
                        "enum": ["orb", "sift", "akaze", "brisk"],
                        "default": "orb",
                        "description": "Feature extractor used to build correspondences when src_points/dst_points are not provided. ORB is fast; SIFT is often more distinctive when available. Default: 'orb'.",
                    },
                    "matcher": {
                        "type": "string",
                        "enum": ["bf", "flann"],
                        "default": "bf",
                        "description": "Descriptor matcher backend used for automatic correspondences. 'bf' is simple brute-force matching; 'flann' can be faster for larger descriptor sets. Default: 'bf'.",
                    },
                    "match_mode": {
                        "type": "string",
                        "enum": ["match", "knn"],
                        "default": "knn",
                        "description": "Descriptor match selection mode. 'knn' enables Lowe ratio filtering for fewer false matches; 'match' keeps nearest-neighbor matches directly. Default: 'knn'.",
                    },
                    "ratio_test": {"type": "number", "description": "Lowe ratio threshold for KNN matching. Lower values are stricter and keep fewer but cleaner matches. Default: 0.75."},
                }
            ),
        },
        ["source_image_index", "target_image_index"],
    ),
    _tool_spec(
        "multi_ecc_align",
        "Aligns two same-size images by maximizing the Enhanced Correlation Coefficient with cv2.findTransformECC.",
        {
            "source_image_index": _image_index_param("Index of the moving or source image"),
            "target_image_index": _image_index_param("Index of the fixed or reference image"),
            "param": _param_schema(
                {
                    "motion_model": {"type": "string", "description": "Transform family optimized by ECC. Use 'translation' for shifts only, 'euclidean' for shift+rotation, 'affine' for moderate viewpoint/scale changes, and 'homography' for perspective changes. Default: 'affine'."},
                    "number_of_iterations": {"type": "integer", "description": "Maximum ECC optimization iterations. Increase when alignment is hard but already close; default: 100."},
                    "epsilon": {"type": "number", "description": "ECC convergence threshold. Smaller values demand finer convergence and may run longer. Default: 1e-6."},
                    "gauss_filt_size": {"type": "integer", "description": "Gaussian smoothing kernel size used before ECC. Larger values can stabilize noisy images but reduce fine detail. Default: 5."},
                    "warp_output": {"type": "boolean", "description": "Return a visualization blending the warped source with the target. Default: true; false returns a target copy while still reporting the transform."},
                }
            ),
        },
        ["source_image_index", "target_image_index"],
    ),
    _tool_spec(
        "multi_phase_correlate",
        "Estimates translational shift between two same-size images using cv2.phaseCorrelate.",
        {
            "image_a_index": _image_index_param("Index of the first input image"),
            "image_b_index": _image_index_param("Index of the second input image"),
            "param": _param_schema(
                {
                    "window": {"type": "string", "description": "Optional frequency-domain window. 'hann' reduces edge artifacts for phase correlation; 'none' uses raw images. Default: 'hann'."},
                    "return_response": {"type": "boolean", "description": "Whether the phase-correlation response score is requested in metadata. Current implementation records the response score; higher response generally means a more reliable shift. Default: true."},
                }
            ),
        },
        ["image_a_index", "image_b_index"],
    ),
    _tool_spec(
        "multi_stitcher",
        "Builds a panorama or scan-style mosaic from multiple overlapping images using cv2.Stitcher_create.",
        {
            "image_indices": _image_indices_param("Ordered or unordered list of overlapping image indices", 2),
            "param": _param_schema(
                {
                    "mode": {"type": "string", "description": "OpenCV stitcher mode. 'panorama' expects images from a rotating camera; 'scans' is better for flat scans or affine-like motion. Default: 'panorama'."},
                    "pano_confidence_thresh": {"type": "number", "description": "Optional confidence threshold for accepting panorama matches. Lower values may stitch harder cases but can increase false joins."},
                }
            ),
        },
        ["image_indices"],
    ),
    _tool_spec(
        "multi_optical_flow",
        "Estimates apparent motion between two same-size frames using dense Farneback flow or sparse pyramidal Lucas-Kanade flow. In pyr_lk mode, if points are omitted, the tool automatically seeds tracking points with goodFeaturesToTrack.",
        {
            "prev_image_index": _image_index_param("Index of the previous frame or reference image"),
            "next_image_index": _image_index_param("Index of the next frame or current image"),
            "param": _param_schema(
                {
                    "method": {"type": "string", "description": "Optical-flow method. 'farneback' computes dense motion for every pixel; 'pyr_lk' tracks sparse points with pyramidal Lucas-Kanade. Default: 'farneback'."},
                    "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Optional initial tracking points [[x, y], ...] for sparse Lucas-Kanade mode. If omitted, goodFeaturesToTrack selects points automatically."},
                    "win_size": {"type": "integer", "description": "Local search window size in pixels for motion estimation. Larger windows handle larger motion but can blur local detail. Default: 15."},
                    "max_level": {"type": "integer", "description": "Number of pyramid levels for multi-scale motion estimation. Higher values help larger displacements. Default: 3."},
                }
            ),
        },
        ["prev_image_index", "next_image_index"],
    ),
    _tool_spec(
        "multi_background_subtraction",
        "Estimates foreground masks from a frame sequence using cv2.createBackgroundSubtractorMOG2 or cv2.createBackgroundSubtractorKNN.",
        {
            "image_indices": _image_indices_param("Ordered list of video frame indices", 2),
            "param": _param_schema(
                {
                    "method": {"type": "string", "description": "Background-subtraction algorithm. 'mog2' uses Gaussian mixture modeling and supports shadows; 'knn' uses nearest-neighbor background modeling. Default: 'mog2'."},
                    "history": {"type": "integer", "description": "Number of recent frames used by the background model. Larger values adapt more slowly but can be more stable."},
                    "var_threshold": {"type": "number", "description": "MOG2 variance threshold for deciding foreground. Higher values are less sensitive and produce smaller foreground masks."},
                    "dist2_threshold": {"type": "number", "description": "KNN squared-distance threshold for deciding foreground. Higher values are less sensitive to small appearance changes."},
                    "detect_shadows": {"type": "boolean", "description": "Enable shadow detection in the subtractor. Useful for video scenes with moving shadows; default follows the selected method."},
                    "target_index": {"type": "integer", "description": "Zero-based frame offset in image_indices whose foreground mask should be returned. **This stays 0-based even though image_indices are 1-based.** If omitted, the tool returns the mask from the last frame in the sequence."},
                }
            ),
        },
        ["image_indices"],
    ),
    _tool_spec(
        "multi_template_match",
        "Locates a template inside a search image using cv2.matchTemplate.",
        {
            "image_index": _image_index_param("Index of the search image"),
            "template_image_index": _image_index_param("Index of the template image"),
            "mask_image_index": _image_index_param("Optional template mask image index"),
            "param": _param_schema(
                {
                    "method": {"type": "string", "description": "Template matching score method. Normalized methods are easier to threshold across images; 'ccoeff_normed' is a robust default where higher is better, while 'sqdiff' methods treat lower scores as better. The tool interprets score_threshold accordingly: max allowed score for sqdiff methods, min required score for the others."},
                    "top_k": {"type": "integer", "description": "Maximum number of non-overlapping template matches to keep, sorted by score. Default: 1."},
                    "score_threshold": {"type": "number", "description": "Optional score cutoff for keeping matches. For sqdiff methods this is a maximum allowed score; for other methods it is a minimum required score."},
                }
            ),
        },
        ["image_index", "template_image_index"],
    ),
    _tool_spec(
        "multi_feature_describe",
        "Detects keypoints and computes descriptors for one or more images using feature extractors such as ORB, SIFT, AKAZE, or BRISK.",
        {
            "image_indices": _image_indices_param("One or more image indices to process", 1),
            "param": _param_schema(
                {
                    "method": {"type": "string", "description": "Feature extractor. ORB is fast and binary, SIFT is scale/rotation robust when available, AKAZE works well on nonlinear scale spaces, and BRISK is another binary keypoint option. Default: 'orb'."},
                    "max_features": {"type": "integer", "description": "Maximum retained keypoints for detectors that support this limit. Increase for richer matching at higher cost. Default: 500."},
                    "scale_factor": {"type": "number", "description": "Image pyramid scale factor for ORB-like methods. Smaller values sample scales more densely; default: 1.2."},
                    "n_levels": {"type": "integer", "description": "Number of pyramid levels for ORB-like methods. More levels improve scale coverage but add cost. Default: 8."},
                }
            ),
        },
        ["image_indices"],
    ),
    _tool_spec(
        "multi_descriptor_match",
        "Matches local feature descriptors between two images using BFMatcher or FlannBasedMatcher.",
        {
            "image_a_index": _image_index_param("Index of the first input image"),
            "image_b_index": _image_index_param("Index of the second input image"),
            "param": _param_schema(
                {
                    "feature_method": {"type": "string", "description": "Feature extractor used before matching. ORB/AKAZE/BRISK produce binary descriptors; SIFT produces float descriptors. Default: 'orb'."},
                    "matcher": {"type": "string", "description": "Descriptor matcher backend. 'bf' brute-force is predictable for small sets; 'flann' can be faster for larger sets. Default: 'bf'."},
                    "match_mode": {"type": "string", "description": "Matching strategy. 'knn' compares nearest and second-nearest matches for ratio filtering; 'match' keeps direct nearest-neighbor matches. Default: 'knn'."},
                    "norm_type": {"type": "string", "description": "Descriptor distance norm override. Use hamming/hamming2 for binary descriptors and l2/l1 for float descriptors; omitted value is inferred from feature_method."},
                    "cross_check": {"type": "boolean", "description": "Enable BFMatcher mutual nearest-neighbor cross-check in match mode for stricter matches. Default: false."},
                    "k": {"type": "integer", "description": "Number of nearest neighbors requested for KNN matching. Must be at least 2 for Lowe ratio filtering; default: 2."},
                    "ratio_test": {"type": "number", "description": "Lowe ratio threshold for filtering KNN matches. Lower values are stricter and keep fewer but more reliable matches. Default: 0.75."},
                }
            ),
        },
        ["image_a_index", "image_b_index"],
    ),
    _tool_spec(
        "multi_stereo_disparity",
        "Computes a disparity map from a rectified stereo pair using cv2.StereoBM_create or cv2.StereoSGBM_create.",
        {
            "left_image_index": _image_index_param("Index of the left rectified image"),
            "right_image_index": _image_index_param("Index of the right rectified image"),
            "param": _param_schema(
                {
                    "method": {"type": "string", "description": "Stereo matcher. 'bm' is block matching and faster; 'sgbm' is semi-global block matching and usually smoother/more accurate. Default: 'sgbm'."},
                    "min_disparity": {"type": "integer", "description": "Minimum disparity search offset. Use nonzero values when the expected disparity range starts away from zero. Default: 0."},
                    "num_disparities": {"type": "integer", "description": "Size of the disparity search range. Must be a positive multiple of 16; larger values cover more depth variation but cost more. Default: 64."},
                    "block_size": {"type": "integer", "description": "Odd matching window size in pixels. Larger windows are smoother and more robust on textureless regions but blur depth edges. Default: 7."},
                    "uniqueness_ratio": {"type": "integer", "description": "Margin by which the best stereo match must beat alternatives. Higher values reject ambiguous matches. Default: 10 for SGBM."},
                    "speckle_window_size": {"type": "integer", "description": "Maximum connected disparity region size considered speckle noise. Larger values remove bigger isolated regions; 0 disables filtering."},
                    "speckle_range": {"type": "integer", "description": "Maximum disparity variation within a speckle region. Smaller values make speckle filtering stricter; 0 disables the range test."},
                }
            ),
        },
        ["left_image_index", "right_image_index"],
    ),
]


def _strip_internal_markers(node):
    """Recursively remove all 'x-*' extension keys from a schema tree."""
    if isinstance(node, dict):
        return {
            k: _strip_internal_markers(v)
            for k, v in node.items()
            if not (isinstance(k, str) and k.startswith("x-"))
        }
    if isinstance(node, list):
        return [_strip_internal_markers(item) for item in node]
    return node


# Step 1: build the whitelist while markers are still present.
# Maps tool_name -> {top_level_key: "scalar" | "array"} for image-registry refs.
# This is the source of truth for the dispatcher's 1-based -> 0-based translation.
_IMAGE_REGISTRY_REF_KEYS: Dict[str, Dict[str, str]] = {}
for _spec in MULTI_TOOL_SPECS:
    _refs: Dict[str, str] = {}
    for _key, _schema in _spec["parameters"].get("properties", {}).items():
        if isinstance(_schema, dict) and _schema.get("x-image-registry-ref"):
            _refs[_key] = "array" if _schema.get("type") == "array" else "scalar"
    _IMAGE_REGISTRY_REF_KEYS[_spec["name"]] = _refs

# Step 2: strip markers so they never leak to the API/model.
MULTI_TOOL_SPECS = [_strip_internal_markers(spec) for spec in MULTI_TOOL_SPECS]


def build_atomic_tools_schema() -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    for spec in MULTI_TOOL_SPECS:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": copy.deepcopy(spec["parameters"]),
                },
            }
        )
    return tools


def build_multi_tools_schema() -> List[Dict[str, Any]]:
    return build_atomic_tools_schema()


_MULTI_TOOL_SPEC_BY_NAME: Dict[str, Dict[str, Any]] = {spec["name"]: spec for spec in MULTI_TOOL_SPECS}


def _expected_top_level_keys(tool_name: str) -> Optional[set]:
    spec = _MULTI_TOOL_SPEC_BY_NAME.get(tool_name)
    if spec is None:
        return None
    return set(spec["parameters"].get("properties", {}).keys())


def execute_tool_call(state: AtomicState, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    fn = TOOL_FUNCTIONS.get(tool_name)
    if fn is None:
        raise ValueError(f"Unsupported multi-image tool '{tool_name}'.")

    expected = _expected_top_level_keys(tool_name)
    if expected is not None:
        unknown = [key for key in arguments.keys() if key not in expected]
        if unknown:
            raise ValueError(
                f"Unsupported argument(s) {sorted(unknown)} for {tool_name}; "
                f"expected: {sorted(expected)}."
            )

    refs = _IMAGE_REGISTRY_REF_KEYS.get(tool_name, {})
    n = len(state.images)
    translated: Dict[str, Any] = {}
    for key, value in arguments.items():
        kind = refs.get(key)
        if kind == "array":
            if not value:
                raise ValueError(f"{key} must contain at least one image index.")
            indices = [int(v) for v in value]
            for v in indices:
                if not (1 <= v <= n):
                    raise ValueError(
                        f"Invalid index {v} in {key}. Valid range: 1-{n}."
                    )
            translated[key] = [v - 1 for v in indices]
        elif kind == "scalar":
            if value is None:
                translated[key] = None
                continue
            v = int(value)
            if not (1 <= v <= n):
                raise ValueError(f"Invalid {key} {v}. Valid range: 1-{n}.")
            translated[key] = v - 1
        else:
            # param dicts and anything not on the whitelist passes through
            # unchanged (e.g. param.target_index in multi_background_subtraction
            # is an internal 0-based frame offset, not a registry index).
            translated[key] = value

    return fn(state=state, **translated)


def get_tool_names() -> List[str]:
    return list(TOOL_FUNCTIONS.keys())


__all__ = [
    "AtomicState",
    "build_atomic_tools_schema",
    "build_multi_tools_schema",
    "execute_tool_call",
    "get_tool_names",
]
__all__.extend(sorted(fn.__name__ for fn in TOOL_FUNCTIONS.values()))
