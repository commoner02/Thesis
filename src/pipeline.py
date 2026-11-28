"""PyTorch-free assistive inference pipeline: coords, ONNX detector, geometric association & cropped OCR."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import cv2
import numpy as np

from src.data_prep import COCO_NAMES

BBox = tuple[float, float, float, float]
SpatialZone = Literal["Left", "Center", "Right"]


class _BBoxMixin:
    xyxy: BBox
    conf: float

    def _validate(self) -> None:
        x1, y1, x2, y2 = (float(v) for v in self.xyxy)
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid xyxy box: {self.xyxy}")
        if not 0.0 <= float(self.conf) <= 1.0:
            raise ValueError(f"conf must be in [0, 1], got {self.conf}")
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
        return (0.5 * (self.xyxy[0] + self.xyxy[2]), 0.5 * (self.xyxy[1] + self.xyxy[3]))


@dataclass
class DetectionBox(_BBoxMixin):
    xyxy: BBox
    conf: float
    class_id: int
    class_name: str

    def __post_init__(self) -> None:
        self._validate()


@dataclass
class TextRegionBox(_BBoxMixin):
    xyxy: BBox
    conf: float
    text: str | None = None
    ocr_conf: float | None = None

    def __post_init__(self) -> None:
        self._validate()


@dataclass
class AssociatedObject:
    obj: DetectionBox | None
    linked_texts: list[TextRegionBox]
    priority_score: float
    zone: SpatialZone


@dataclass
class FrameResult:
    frame_id: int
    objects: list[DetectionBox] = field(default_factory=list)
    text_regions: list[TextRegionBox] = field(default_factory=list)
    associations: list[AssociatedObject] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def letterbox_image(
    img_bgr: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad `img_bgr` keeping aspect ratio; return `(img, scale, (pad_w, pad_h))`."""
    h, w = img_bgr.shape[:2]
    target = (new_shape, new_shape) if isinstance(new_shape, int) else (int(new_shape[0]), int(new_shape[1]))
    scale = min(target[0] / h, target[1] / w)
    new_unpad = (int(round(w * scale)), int(round(h * scale)))
    dw, dh = (target[1] - new_unpad[0]) / 2.0, (target[0] - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img_bgr = cv2.resize(img_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    if padded.shape[0] != target[0] or padded.shape[1] != target[1]:
        padded = cv2.resize(padded, (target[1], target[0]), interpolation=cv2.INTER_LINEAR)
    return padded, float(scale), (float(left), float(top))


def unletterbox_boxes(
    xyxy: np.ndarray, scale: float, pad_w: float, pad_h: float, orig_h: int, orig_w: int
) -> np.ndarray:
    arr = np.asarray(xyxy, dtype=np.float64).copy()
    if arr.size == 0:
        return arr.reshape((0, 4))
    arr[:, [0, 2]] = np.clip((arr[:, [0, 2]] - pad_w) / float(scale), 0.0, float(orig_w))
    arr[:, [1, 3]] = np.clip((arr[:, [1, 3]] - pad_h) / float(scale), 0.0, float(orig_h))
    return arr


def crop_with_padding(
    img_bgr: np.ndarray, xyxy: BBox, pad_ratio: float = 0.15
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    img_h, img_w = img_bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    pad_x = max(1.0, x2 - x1) * float(pad_ratio)
    pad_y = max(1.0, y2 - y1) * float(pad_ratio)
    cx1, cy1 = max(0, int(np.floor(x1 - pad_x))), max(0, int(np.floor(y1 - pad_y)))
    cx2, cy2 = min(img_w, int(np.ceil(x2 + pad_x))), min(img_h, int(np.ceil(y2 + pad_y)))
    if cx2 <= cx1 or cy2 <= cy1:
        return np.zeros((0, 0, 3), dtype=img_bgr.dtype), (cx1, cy1, cx1, cy1)
    return img_bgr[cy1:cy2, cx1:cx2].copy(), (cx1, cy1, cx2, cy2)


def decode_head_numpy(
    pred_array: np.ndarray,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    max_det: int = 300,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode `(B, 4+nc, 8400)` NumPy head output using greedy class-aware NMS."""
    results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(pred_array.shape[0]):
        preds = pred_array[i].T
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), cls_ids]
        mask = scores >= conf_thres
        if not np.any(mask):
            results.append(
                (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            )
            continue

        b, s, c = preds[mask, :4], scores[mask].astype(np.float32), cls_ids[mask].astype(np.int64)
        xyxy = np.stack(
            (b[:, 0] - 0.5 * b[:, 2], b[:, 1] - 0.5 * b[:, 3], b[:, 0] + 0.5 * b[:, 2], b[:, 1] + 0.5 * b[:, 3]),
            axis=1,
        ).astype(np.float32)

        shifted = xyxy + c.astype(np.float32)[:, None] * 7680.0
        x1, y1, x2, y2 = shifted[:, 0], shifted[:, 1], shifted[:, 2], shifted[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = np.argsort(-s, kind="mergesort")
        keep: list[int] = []
        while order.size > 0 and len(keep) < max_det:
            k = int(order[0])
            keep.append(k)
            if order.size == 1:
                break
            rest = order[1:]
            inter = np.maximum(0.0, np.minimum(x2[k], x2[rest]) - np.maximum(x1[k], x1[rest])) * np.maximum(
                0.0, np.minimum(y2[k], y2[rest]) - np.maximum(y1[k], y1[rest])
            )
            union = areas[k] + areas[rest] - inter
            order = rest[np.where(union > 0.0, inter / union, 0.0) <= iou_thres]
        keep_arr = np.asarray(keep, dtype=np.int64)
        results.append((xyxy[keep_arr], s[keep_arr], c[keep_arr]))
    return results


class ONNXDetector:
    """PyTorch-free ONNX Runtime dual-head detector for laptop and Raspberry Pi 5."""

    def __init__(
        self,
        onnx_path: str | Path,
        imgsz: int = 640,
        conf_thres_obj: float = 0.35,
        conf_thres_txt: float = 0.30,
        iou_thres: float = 0.45,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        self.imgsz = int(imgsz)
        self.conf_thres_obj = float(conf_thres_obj)
        self.conf_thres_txt = float(conf_thres_txt)
        self.iou_thres = float(iou_thres)
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.runtime_name = "onnx_cpu"

    def detect(self, frame_bgr: np.ndarray) -> tuple[list[DetectionBox], list[TextRegionBox]]:
        orig_h, orig_w = frame_bgr.shape[:2]
        lb_bgr, scale, (pad_w, pad_h) = letterbox_image(frame_bgr, new_shape=self.imgsz)
        blob = np.transpose(cv2.cvtColor(lb_bgr, cv2.COLOR_BGR2RGB), (2, 0, 1))[None, ...].astype(np.float32) / 255.0
        obj_out, txt_out = self.session.run(self.output_names, {self.input_name: blob})

        obj_xyxy, obj_conf, obj_cls = decode_head_numpy(obj_out, self.conf_thres_obj, self.iou_thres)[0]
        txt_xyxy, txt_conf, _ = decode_head_numpy(txt_out, self.conf_thres_txt, self.iou_thres)[0]
        obj_raw = unletterbox_boxes(obj_xyxy, scale, pad_w, pad_h, orig_h, orig_w)
        txt_raw = unletterbox_boxes(txt_xyxy, scale, pad_w, pad_h, orig_h, orig_w)

        objs = [
            DetectionBox(tuple(float(v) for v in obj_raw[i]), float(obj_conf[i]), int(obj_cls[i]), COCO_NAMES.get(int(obj_cls[i]), str(int(obj_cls[i]))))
            for i in range(len(obj_raw))
        ]
        txts = [
            TextRegionBox(tuple(float(v) for v in txt_raw[i]), float(txt_conf[i]))
            for i in range(len(txt_raw))
        ]
        return objs, txts


class GeometricAssociator:
    """Links text boxes to objects via containment (IoTA) + center proximity and assigns 2D zones."""

    def __init__(
        self,
        iota_containment_thres: float = 0.40,
        max_center_dist_norm: float = 0.25,
        zone_left_max: float = 0.333,
        zone_center_max: float = 0.667,
    ) -> None:
        self.iota_containment_thres = float(iota_containment_thres)
        self.max_center_dist_norm = float(max_center_dist_norm)
        self.zone_left_max = float(zone_left_max)
        self.zone_center_max = float(zone_center_max)

    def _zone(self, cx: float, frame_w: int) -> SpatialZone:
        nx = cx / float(max(1, frame_w))
        if nx < self.zone_left_max:
            return "Left"
        return "Center" if nx <= self.zone_center_max else "Right"

    def associate(
        self, objects: list[DetectionBox], text_regions: list[TextRegionBox], frame_shape: tuple[int, int]
    ) -> list[AssociatedObject]:
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        diag = max(1.0, math.hypot(frame_w, frame_h))
        linked: dict[int, list[TextRegionBox]] = {i: [] for i in range(len(objects))}
        standalone: list[TextRegionBox] = []

        for txt in text_regions:
            t_area = max(1e-6, txt.area)
            tcx, tcy = txt.center
            best_idx: int | None = None
            best_key = (-1.0, float("-inf"))

            for idx, obj in enumerate(objects):
                inter = max(0.0, min(obj.xyxy[2], txt.xyxy[2]) - max(obj.xyxy[0], txt.xyxy[0])) * max(
                    0.0, min(obj.xyxy[3], txt.xyxy[3]) - max(obj.xyxy[1], txt.xyxy[1])
                )
                iota = inter / t_area
                norm_dist = math.hypot(tcx - obj.center[0], tcy - obj.center[1]) / diag
                if iota >= self.iota_containment_thres or norm_dist <= self.max_center_dist_norm:
                    key = (iota, -norm_dist)
                    if best_idx is None or key > best_key:
                        best_idx, best_key = idx, key

            if best_idx is not None:
                linked[best_idx].append(txt)
            else:
                standalone.append(txt)

        out = [
            AssociatedObject(
                obj=obj,
                linked_texts=sorted(linked[i], key=lambda t: -t.conf),
                priority_score=float(obj.conf + (0.25 if linked[i] else 0.0)),
                zone=self._zone(obj.center[0], frame_w),
            )
            for i, obj in enumerate(objects)
        ]
        for txt in standalone:
            out.append(AssociatedObject(obj=None, linked_texts=[txt], priority_score=float(txt.conf), zone=self._zone(txt.center[0], frame_w)))
        out.sort(key=lambda a: -a.priority_score)
        return out


class CroppedRapidOCR:
    """Runs English-capable RapidOCR in recognition-only mode (`use_det=False`)."""

    def __init__(
        self,
        min_crop_width_px: int = 12,
        min_crop_height_px: int = 10,
        min_laplacian_var: float = 0.0,
        use_cls: bool = False,
        ocr_callable: Callable[..., tuple[Any, Any]] | None = None,
    ) -> None:
        self.min_crop_width_px = int(min_crop_width_px)
        self.min_crop_height_px = int(min_crop_height_px)
        self.min_laplacian_var = float(min_laplacian_var)
        self.use_cls = bool(use_cls)
        self._ocr_fn = ocr_callable

    def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float] | None:
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
            return None
        h, w = crop_bgr.shape[:2]
        if w < self.min_crop_width_px or h < self.min_crop_height_px:
            return None
        if self.min_laplacian_var > 0.0:
            blur_var = float(cv2.Laplacian(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            if blur_var < self.min_laplacian_var:
                return None

        if self._ocr_fn is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr_fn = RapidOCR()
        res = self._ocr_fn(crop_bgr, use_det=False, use_cls=self.use_cls, use_rec=True)
        if hasattr(res, "txts"):
            txts = getattr(res, "txts") or []
            scores = getattr(res, "scores") or [1.0] * len(txts)
            raw = list(zip(txts, scores))
        else:
            raw = res[0] if isinstance(res, tuple) and len(res) == 2 else res
        if not raw:
            return None

        best_txt, best_conf = "", 0.0
        for item in raw:
            txt_s, conf = (str(item[0]).strip(), float(item[1])) if len(item) == 2 else (str(item[1]).strip(), float(item[2]))
            if txt_s and conf >= best_conf:
                best_txt, best_conf = txt_s, conf
        return (best_txt, max(0.0, min(1.0, best_conf))) if best_txt else None


class AssistivePipeline:
    """End-to-end assistive pipeline: detector -> geometric association -> selective cropped OCR."""

    def __init__(
        self,
        detector: Any,
        associator: GeometricAssociator | None = None,
        recognizer: CroppedRapidOCR | None = None,
        crop_padding_ratio: float = 0.15,
        top_k_ocr: int = 5,
    ) -> None:
        self.detector = detector
        self.associator = associator or GeometricAssociator()
        self.recognizer = recognizer or CroppedRapidOCR()
        self.crop_padding_ratio = float(crop_padding_ratio)
        self.top_k_ocr = int(top_k_ocr)

    def process_frame(self, frame_bgr: np.ndarray, frame_id: int = 0) -> FrameResult:
        t_start = time.perf_counter()
        t0 = time.perf_counter()
        objects, text_regions = self.detector.detect(frame_bgr)
        det_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        associations = self.associator.associate(objects, text_regions, frame_bgr.shape[:2])
        assoc_ms = (time.perf_counter() - t1) * 1000.0

        seen: set[int] = set()
        queue: list[TextRegionBox] = []
        for a in associations:
            for tb in a.linked_texts:
                if id(tb) not in seen:
                    seen.add(id(tb))
                    queue.append(tb)
                    if len(queue) >= self.top_k_ocr:
                        break
            if len(queue) >= self.top_k_ocr:
                break

        t2 = time.perf_counter()
        for tb in queue:
            crop, _ = crop_with_padding(frame_bgr, tb.xyxy, pad_ratio=self.crop_padding_ratio)
            rec = self.recognizer.recognize_crop(crop)
            if rec is not None:
                tb.text, tb.ocr_conf = rec
        ocr_ms = (time.perf_counter() - t2) * 1000.0

        return FrameResult(
            frame_id=frame_id,
            objects=objects,
            text_regions=text_regions,
            associations=associations,
            timings_ms={
                "detector": det_ms,
                "association": assoc_ms,
                "ocr": ocr_ms,
                "total": (time.perf_counter() - t_start) * 1000.0,
            },
        )


def render_overlay(frame_bgr: np.ndarray, result: FrameResult) -> np.ndarray:
    """Draw blue object boxes, red text boxes, recognized strings, and 2D spatial zones."""
    vis = frame_bgr.copy()
    for a in result.associations:
        if a.obj is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in a.obj.xyxy)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 140, 0), 2)
            cv2.putText(vis, f"{a.obj.class_name} {a.obj.conf:.2f} [{a.zone}]", (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 140, 0), 2)
        for tb in a.linked_texts:
            tx1, ty1, tx2, ty2 = (int(round(v)) for v in tb.xyxy)
            cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (0, 0, 255), 2)
            lbl = f'"{tb.text}" ({tb.ocr_conf:.2f})' if tb.text else f"text {tb.conf:.2f}"
            cv2.putText(vis, lbl, (tx1, max(20, ty1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return vis
