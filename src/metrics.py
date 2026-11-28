"""Evaluation metrics (mAP, small-text recall, CER/WER), 3-way stress degradations & profiler."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import psutil

from src.pipeline import DetectionBox, TextRegionBox

LEDGER_COLUMNS: tuple[str, ...] = (
    "exp_id", "description", "runtime", "params_m", "gflops",
    "obj_map50", "obj_map50_95", "txt_map50", "txt_f1", "txt_small_recall",
    "ocr_cer", "ocr_wer", "mean_ms", "p95_ms", "peak_ram_mb", "notes",
)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a, b = boxes_a.astype(np.float64), boxes_b.astype(np.float64)
    inter = np.maximum(0.0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])) * np.maximum(
        0.0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    )
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if recalls.size == 0 or precisions.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    chg = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[chg + 1] - mrec[chg]) * mpre[chg + 1]))


def _greedy_match(gt: np.ndarray, pred: np.ndarray, confs: np.ndarray, iou_thres: float) -> tuple[np.ndarray, set[int]]:
    if len(pred) == 0:
        return np.zeros((0,), dtype=bool), set()
    order = np.argsort(-confs, kind="mergesort")
    tp = np.zeros(len(pred), dtype=bool)
    matched: set[int] = set()
    if len(gt) == 0:
        return tp, matched
    ious = box_iou_matrix(pred, gt)
    for pi in order:
        best_g, best_v = -1, iou_thres
        for gi in range(len(gt)):
            if gi not in matched and ious[pi, gi] >= best_v:
                best_g, best_v = gi, float(ious[pi, gi])
        if best_g >= 0:
            matched.add(best_g)
            tp[pi] = True
    return tp, matched


def _eval_single_class(
    gt_per_img: Sequence[np.ndarray],
    pred_per_img: Sequence[tuple[np.ndarray, np.ndarray]],
    iou_thres: float,
    conf_thres: float,
) -> tuple[float, float, float, float]:
    total_gt = sum(len(g) for g in gt_per_img)
    if total_gt == 0:
        return 0.0, 0.0, 0.0, 0.0

    confs_all, tps_all = [], []
    tp_c = pred_c = 0
    for gt_b, (pr_b, pr_c) in zip(gt_per_img, pred_per_img):
        if len(pr_b) == 0:
            continue
        tp, _ = _greedy_match(gt_b, pr_b, pr_c, iou_thres)
        confs_all.append(pr_c)
        tps_all.append(tp)
        m = pr_c >= conf_thres
        if np.any(m):
            tpc, _ = _greedy_match(gt_b, pr_b[m], pr_c[m], iou_thres)
            tp_c += int(np.sum(tpc))
            pred_c += int(np.sum(m))

    if not confs_all:
        return 0.0, 0.0, 0.0, 0.0
    order = np.argsort(-np.concatenate(confs_all), kind="mergesort")
    tps_s = np.concatenate(tps_all).astype(np.float64)[order]
    tp_cum = np.cumsum(tps_s)
    fp_cum = np.cumsum(1.0 - tps_s)
    ap = compute_ap(tp_cum / total_gt, tp_cum / np.maximum(tp_cum + fp_cum, 1e-12))
    prec = float(tp_c / pred_c) if pred_c > 0 else 0.0
    rec = float(tp_c / total_gt)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return ap, prec, rec, f1


def evaluate_object_detections(
    gt_per_image: Sequence[Sequence[DetectionBox]],
    pred_per_image: Sequence[Sequence[DetectionBox]],
    conf_thres: float = 0.25,
    compute_map50_95: bool = True,
) -> dict[str, float]:
    present = sorted({b.class_id for imgs in gt_per_image for b in imgs})
    if not present:
        return {"obj_map50": 0.0, "obj_map50_95": 0.0, "obj_precision": 0.0, "obj_recall": 0.0, "obj_f1": 0.0}

    thrs = [0.50 + 0.05 * i for i in range(10)] if compute_map50_95 else [0.50]
    ap50s, ap50_95s = [], []
    tp_sum = pred_sum = gt_sum = 0

    for cid in present:
        g_cls, p_cls = [], []
        for g_boxes, p_boxes in zip(gt_per_image, pred_per_image):
            g_arr = np.array([b.xyxy for b in g_boxes if b.class_id == cid], dtype=np.float64)
            p_filt = [b for b in p_boxes if b.class_id == cid]
            g_cls.append(g_arr if g_arr.size else np.zeros((0, 4), dtype=np.float64))
            p_cls.append(
                (np.array([b.xyxy for b in p_filt], dtype=np.float64), np.array([b.conf for b in p_filt], dtype=np.float64))
                if p_filt else (np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64))
            )
        aps = [_eval_single_class(g_cls, p_cls, t, conf_thres)[0] for t in thrs]
        ap50s.append(aps[0])
        ap50_95s.append(float(np.mean(aps)))

        for ga, (pa, ca) in zip(g_cls, p_cls):
            gt_sum += len(ga)
            m = ca >= conf_thres
            if np.any(m):
                tpc, _ = _greedy_match(ga, pa[m], ca[m], 0.50)
                tp_sum += int(np.sum(tpc))
                pred_sum += int(np.sum(m))

    prec = float(tp_sum / pred_sum) if pred_sum > 0 else 0.0
    rec = float(tp_sum / gt_sum) if gt_sum > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"obj_map50": float(np.mean(ap50s)), "obj_map50_95": float(np.mean(ap50_95s)), "obj_precision": prec, "obj_recall": rec, "obj_f1": f1}


def evaluate_text_regions(
    gt_per_image: Sequence[Sequence[TextRegionBox]],
    pred_per_image: Sequence[Sequence[TextRegionBox]],
    image_areas: Sequence[float],
    conf_thres: float = 0.25,
    small_area_frac: float = 0.01,
) -> dict[str, float | None]:
    g_arrs, p_arrs = [], []
    small_tot = small_hit = 0
    for g_boxes, p_boxes, area in zip(gt_per_image, pred_per_image, image_areas):
        ga = np.array([b.xyxy for b in g_boxes], dtype=np.float64) if g_boxes else np.zeros((0, 4), dtype=np.float64)
        pa = np.array([b.xyxy for b in p_boxes], dtype=np.float64) if p_boxes else np.zeros((0, 4), dtype=np.float64)
        ca = np.array([b.conf for b in p_boxes], dtype=np.float64) if p_boxes else np.zeros((0,), dtype=np.float64)
        g_arrs.append(ga)
        p_arrs.append((pa, ca))
        m = ca >= conf_thres
        matched_ids = _greedy_match(ga, pa[m], ca[m], 0.50)[1] if np.any(m) else set()
        for idx, gb in enumerate(g_boxes):
            if gb.area < small_area_frac * float(area):
                small_tot += 1
                if idx in matched_ids:
                    small_hit += 1

    ap50, prec, rec, f1 = _eval_single_class(g_arrs, p_arrs, 0.50, conf_thres)
    return {
        "txt_map50": ap50, "txt_precision": prec, "txt_recall": rec, "txt_f1": f1,
        "txt_small_recall": float(small_hit / small_tot) if small_tot > 0 else None,
    }


def _levenshtein(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, a in enumerate(seq_a, start=1):
        curr = [i]
        for j, b in enumerate(seq_b, start=1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if a == b else 1)))
        prev = curr
    return prev[-1]


def compute_cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    edits = sum(_levenshtein(r, h) for r, h in zip(references, hypotheses))
    chars = sum(len(r) for r in references)
    return (float(edits / chars) if chars > 0 else (0.0 if edits == 0 else 1.0))


def compute_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    edits = sum(_levenshtein(r.split(), h.split()) for r, h in zip(references, hypotheses))
    words = sum(len(r.split()) for r in references)
    return (float(edits / words) if words > 0 else (0.0 if edits == 0 else 1.0))


def apply_motion_blur(img_bgr: np.ndarray, kernel_size: int = 11) -> np.ndarray:
    k = max(3, int(kernel_size) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / float(k)
    return cv2.filter2D(img_bgr, -1, kernel)


def apply_low_light(img_bgr: np.ndarray, gamma: float = 2.2, gain: float = 0.45) -> np.ndarray:
    norm = np.clip(img_bgr.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.clip(np.power(norm, float(gamma)) * float(gain) * 255.0, 0.0, 255.0).astype(np.uint8)


def evaluate_stress_conditions(
    detector: Any,
    images: Sequence[np.ndarray],
    gt_objs: Sequence[Sequence[DetectionBox]],
    gt_txts: Sequence[Sequence[TextRegionBox]],
    conf_thres: float = 0.25,
) -> dict[str, dict[str, Any]]:
    """Evaluate detector across clean, motion_blur, and low_light conditions."""
    areas = [float(im.shape[0] * im.shape[1]) for im in images]
    suites = {
        "clean": images,
        "motion_blur": [apply_motion_blur(im) for im in images],
        "low_light": [apply_low_light(im) for im in images],
    }
    report: dict[str, dict[str, Any]] = {}
    for name, frames in suites.items():
        p_obj, p_txt = [], []
        for f in frames:
            objs, txts = detector.detect(f)
            p_obj.append(objs)
            p_txt.append(txts)
        report[name] = {
            **evaluate_object_detections(gt_objs, p_obj, conf_thres),
            **evaluate_text_regions(gt_txts, p_txt, areas, conf_thres),
        }
    return report


def count_torch_params_and_gflops(model: Any, imgsz: int = 640) -> tuple[float, float]:
    import copy, torch, thop
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    params_m = float(get_num_params(model) / 1e6)
    gflops = float(get_flops(model, imgsz=imgsz))
    if gflops <= 0.0:
        try:
            macs = thop.profile(copy.deepcopy(model).cpu().eval(), inputs=[torch.zeros((1, 3, imgsz, imgsz))], verbose=False)[0]
            gflops = float(macs / 1e9 * 2.0)
        except Exception:
            gflops = 0.0
    return params_m, gflops


def profile_callable(
    fn: Callable[[Any], Any], sample_inputs: Sequence[Any], warmup: int = 10
) -> dict[str, float]:
    for i in range(warmup):
        fn(sample_inputs[i % len(sample_inputs)])
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss
    latencies: list[float] = []
    for item in sample_inputs:
        t0 = time.perf_counter()
        fn(item)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        peak_rss = max(peak_rss, proc.memory_info().rss)
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "peak_ram_mb": float(peak_rss / (1024.0 * 1024.0)),
    }


def append_ledger_row(ledger_path: str | Path, row: dict[str, Any]) -> None:
    path = Path(ledger_path)
    unknown = set(row.keys()) - set(LEDGER_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown ledger columns: {sorted(unknown)}")
    if not row.get("exp_id"):
        raise ValueError("exp_id is required")

    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    def _fmt(k: str, v: Any) -> str:
        if v is None or v == "":
            return ""
        if isinstance(v, (int, float, np.floating)):
            fv = float(v)
            if k in {"params_m", "gflops"}:
                return f"{fv:.3f}"
            if k in {"mean_ms", "p95_ms", "peak_ram_mb"}:
                return f"{fv:.2f}"
            return f"{fv:.4f}"
        return str(v)

    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(LEDGER_COLUMNS), lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow({col: _fmt(col, row.get(col)) for col in LEDGER_COLUMNS})
