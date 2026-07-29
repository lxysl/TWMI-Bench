from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from common_utils import ensure_dir

ImagePathInput = Union[str, Path]
ImagePathCollection = Union[ImagePathInput, Sequence[ImagePathInput]]


@dataclass
class AtomicState:
    """Shared image registry for atomic single-image and multi-image tools."""

    processed_dir: Path
    orig_paths: Optional[ImagePathCollection] = None
    orig_path: Optional[ImagePathInput] = None
    images: List[Tuple[Path, str]] = field(default_factory=list)
    step: int = 1

    def __post_init__(self) -> None:
        ensure_dir(self.processed_dir)

        seed = self.orig_paths if self.orig_paths is not None else self.orig_path
        if seed is None:
            raise ValueError("AtomicState requires orig_path or orig_paths.")

        normalized = self._normalize_orig_paths(seed)
        if not normalized:
            raise ValueError("AtomicState requires at least one input image.")

        self.orig_paths = normalized
        self.orig_path = normalized[0]
        self.images = [
            (path, "original input image" if len(normalized) == 1 else f"original input image {idx + 1}")
            for idx, path in enumerate(normalized)
        ]
        self.step = len(self.images)

    @staticmethod
    def _normalize_orig_paths(value: ImagePathCollection) -> List[Path]:
        if isinstance(value, (str, Path)):
            return [Path(value)]
        return [Path(path) for path in value]

    def get_image(self, index: int) -> Path:
        if index < 0 or index >= len(self.images):
            # Convert internal 0-based error to user-facing 1-based message so
            # any path that bypasses the dispatcher still surfaces a 1-based
            # range. For negative indices we omit the bad value (printing
            # `index + 1` would render as "0" and mislead readers into
            # thinking 0 is a valid value); see strategy.md §4.
            if index < 0:
                raise ValueError(
                    f"Invalid image index (negative). "
                    f"Valid range: 1-{len(self.images)}."
                )
            raise ValueError(
                f"Invalid image index {index + 1}. "
                f"Valid range: 1-{len(self.images)}."
            )
        return self.images[index][0]

    def add_image(self, path: Path, label: str = "") -> int:
        self.images.append((path, label))
        self.step = len(self.images)
        return len(self.images) - 1

    def next_out(self) -> Path:
        # File name uses 1-based numbering so it matches the labels shown to the model.
        path = self.processed_dir / f"transformed_image_{self.step + 1}.png"
        self.step += 1
        return path

    def get_image_list(self) -> List[Dict[str, Any]]:
        return [
            {"index": index + 1, "path": str(path), "label": label}
            for index, (path, label) in enumerate(self.images)
        ]
