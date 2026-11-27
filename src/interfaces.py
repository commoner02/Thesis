"""Core typed data contracts and hot-swappable module interfaces for E1–E6."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

BBox = tuple[float, float, float, float]
SpatialZone = Literal["Left", "Center", "Right"]
VALID_ZONES: tuple[SpatialZone, ...] = ("Left", "Center", "Right")


class _BBoxMixin:
    """Shared bounding-box validation and geometric properties."""

    xyxy: BBox
    conf: float

    def _validate_box(self) -> None:
        if len(self.xyxy) != 4:
            raise ValueError(f"xyxy must have 4 coordinates, got {len(self.xyxy)}")
        x1, y1, x2, y2 = (float(v) for v in self.xyxy)
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid box coordinates (x2 < x1 or y2 < y1): {self.xyxy}")
        if not 0.0 <= float(self.conf) <= 1.0:
            raise ValueError(f"conf must be in [0.0, 1.0], got {self.conf}")
        self.xyxy = (x1, y1, x2, y2)
        self.conf = float(self.conf)

    @property
    def width(self) -> float:
        return self.xyxy[2] - self.xyxy[0]

    @property
    def height(self) -> float:
        return self.xyxy[3] - self.xyxy[1]

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (
            0.5 * (self.xyxy[0] + self.xyxy[2]),
            0.5 * (self.xyxy[1] + self.xyxy[3]),
        )


@dataclass
class DetectionBox(_BBoxMixin):
    """Single object detection output from Head A or a single-task baseline."""

    xyxy: BBox
    conf: float
    class_id: int
    class_name: str

    def __post_init__(self) -> None:
        self._validate_box()
        if self.class_id < 0:
            raise ValueError(f"class_id must be non-negative, got {self.class_id}")


@dataclass
class TextRegionBox(_BBoxMixin):
    """Single text-region detection output from Head B or an offline teacher."""

    xyxy: BBox
    conf: float
    text: str | None = None
    ocr_conf: float | None = None

    def __post_init__(self) -> None:
        self._validate_box()
        if self.ocr_conf is not None and not 0.0 <= float(self.ocr_conf) <= 1.0:
            raise ValueError(f"ocr_conf must be in [0.0, 1.0], got {self.ocr_conf}")


@dataclass
class AssociatedObject:
    """Object–text association link and 2D spatial layout assignment."""

    obj: DetectionBox | None
    linked_texts: list[TextRegionBox]
    priority_score: float
    zone: SpatialZone

    def __post_init__(self) -> None:
        if self.zone not in VALID_ZONES:
            raise ValueError(f"zone must be one of {VALID_ZONES}, got {self.zone!r}")


@dataclass
class FrameResult:
    """Structured per-frame output across detection, association, OCR, and timing."""

    frame_id: int
    objects: list[DetectionBox] = field(default_factory=list)
    text_regions: list[TextRegionBox] = field(default_factory=list)
    associations: list[AssociatedObject] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame predictions and stage timings to plain Python primitives."""
        return asdict(self)


class BaseDualHeadDetector(ABC):
    """Abstract interface for PyTorch, ONNX, and OpenVINO dual-head detectors."""

    @property
    @abstractmethod
    def runtime_name(self) -> str:
        """Identifier for the backing execution runtime (e.g., 'pytorch', 'onnx')."""

    @abstractmethod
    def detect(
        self, frame_bgr: np.ndarray
    ) -> tuple[list[DetectionBox], list[TextRegionBox]]:
        """Run dual-head inference on one BGR image and return un-letterboxed boxes."""


class BaseAssociationEngine(ABC):
    """Abstract interface for linking detected objects with text-region proposals."""

    @abstractmethod
    def associate(
        self,
        objects: list[DetectionBox],
        text_regions: list[TextRegionBox],
        frame_shape: tuple[int, int],
    ) -> list[AssociatedObject]:
        """Associate objects and text regions, compute priorities, and assign 2D zones."""


class BaseTextRecognizer(ABC):
    """Abstract interface for recognition-only OCR on cropped text patches."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Identifier for the backing text recognition engine."""

    @abstractmethod
    def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float] | None:
        """Recognize text in a tightly cropped BGR patch; return None if skipped/empty."""


class BaseFrameScheduler(ABC):
    """Abstract scheduling hook reserved for optional future adaptive frame skipping (E7)."""

    @abstractmethod
    def should_process(self, frame_id: int, frame_bgr: np.ndarray) -> bool:
        """Return True if the current frame should be processed by the detector."""


class PassThroughFrameScheduler(BaseFrameScheduler):
    """Default no-op scheduler for E1–E6 that processes every incoming frame."""

    def should_process(self, frame_id: int, frame_bgr: np.ndarray) -> bool:
        return True
