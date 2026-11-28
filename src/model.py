"""Unified Dual-Head YOLO11n model, NaN-safe multi-task loss, PyTorch detector, and ONNX export."""

from __future__ import annotations

import math
import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss

from src.data_prep import COCO_NAMES
from src.metrics import box_iou_matrix
from src.pipeline import DetectionBox, TextRegionBox, decode_head_numpy, letterbox_image, unletterbox_boxes


class UnifiedDualHeadYOLO11n(nn.Module):
    """Shared YOLO11n Backbone/Neck -> Head A (80 COCO objects) + Head B (1 text_region)."""

    def __init__(self, weights: str = "yolo11n.pt", freeze_base: bool = False) -> None:
        super().__init__()
        base = YOLO(weights).model
        self.backbone_neck: nn.ModuleList = base.model[:-1]
        self.head_a = copy.deepcopy(base.model[-1])
        self.feat_indices: list[int] = list(self.head_a.f)

        self.head_b = copy.deepcopy(self.head_a)
        self.head_b.nc = 1
        self.head_b.no = 1 + self.head_b.reg_max * 4

        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        for branch in self.head_b.cv3:
            in_ch = branch[-1].in_channels
            conv = nn.Conv2d(in_ch, 1, kernel_size=1)
            nn.init.zeros_(conv.weight)
            nn.init.constant_(conv.bias, prior_bias)
            branch[-1] = conv

        self._frozen_base = False
        if freeze_base:
            self.freeze_backbone_and_head_a()
        else:
            self.unfreeze_all()

    @property
    def neck_channels(self) -> list[int]:
        return [int(branch[0].conv.in_channels) for branch in self.head_a.cv2]

    def _freeze_dfl_bins(self) -> None:
        for head in (self.head_a, self.head_b):
            if hasattr(head, "dfl") and head.dfl is not None:
                for p in head.dfl.parameters():
                    p.requires_grad = False

    def freeze_backbone_and_head_a(self) -> None:
        self._frozen_base = True
        for mod in (self.backbone_neck, self.head_a):
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()
        for p in self.head_b.parameters():
            p.requires_grad = True
        self._freeze_dfl_bins()

    def unfreeze_all(self) -> None:
        self._frozen_base = False
        for p in self.parameters():
            p.requires_grad = True
        self._freeze_dfl_bins()

    def train(self, mode: bool = True) -> "UnifiedDualHeadYOLO11n":
        super().train(mode)
        if mode and self._frozen_base:
            self.backbone_neck.eval()
            self.head_a.eval()
        return self

    def set_export_mode(self, enabled: bool = True) -> None:
        self.head_a.export = enabled
        self.head_b.export = enabled

    def forward(self, x: torch.Tensor) -> tuple[Any, Any]:
        feats: list[torch.Tensor] = []
        for layer in self.backbone_neck:
            if layer.f != -1:
                x = feats[layer.f] if isinstance(layer.f, int) else [x if j == -1 else feats[j] for j in layer.f]
            x = layer(x)
            feats.append(x)
        shared = [feats[idx] for idx in self.feat_indices]
        return self.head_a([f.clone() for f in shared]), self.head_b([f.clone() for f in shared])

    def parameter_audit(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "frozen": total - trainable,
            "trainable": trainable,
            "backbone_neck": sum(p.numel() for p in self.backbone_neck.parameters()),
            "head_a": sum(p.numel() for p in self.head_a.parameters()),
            "head_b": sum(p.numel() for p in self.head_b.parameters()),
        }


class _HeadLossProxy(nn.Module):
    def __init__(self, head: nn.Module, hyp: SimpleNamespace) -> None:
        super().__init__()
        self.model = nn.ModuleList([head])
        self.args = hyp


class DualHeadLoss(nn.Module):
    """Independent Ultralytics `v8DetectionLoss` wrappers for Head A and Head B (empty-batch safe)."""

    def __init__(
        self,
        model: UnifiedDualHeadYOLO11n,
        w_obj: float = 1.0,
        w_txt: float = 1.0,
    ) -> None:
        super().__init__()
        self.w_obj = float(w_obj)
        self.w_txt = float(w_txt)
        hyp = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.obj_loss_fn = v8DetectionLoss(_HeadLossProxy(model.head_a, hyp))
        self.txt_loss_fn = v8DetectionLoss(_HeadLossProxy(model.head_b, hyp))

    @staticmethod
    def _single_loss(
        loss_fn: v8DetectionLoss,
        preds: Any,
        batch_targets: dict[str, torch.Tensor],
        batch_size: int,
    ) -> torch.Tensor:
        if batch_targets["cls"].numel() == 0:
            raw = preds[1] if isinstance(preds, tuple) else preds
            return 0.0 * (raw["boxes"].sum() + raw["scores"].sum())
        loss_vec, _ = loss_fn(preds, batch_targets)
        scalar = loss_vec.sum() / float(max(1, batch_size))
        if not torch.isfinite(scalar):
            raise FloatingPointError(f"Non-finite loss: {scalar}")
        return scalar

    def forward(
        self,
        obj_preds: Any,
        txt_preds: Any,
        obj_targets: dict[str, torch.Tensor],
        txt_targets: dict[str, torch.Tensor],
        batch_size: int,
        compute_obj: bool = True,
        compute_txt: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logs: dict[str, float] = {"loss_obj": 0.0, "loss_txt": 0.0}
        terms: list[torch.Tensor] = []
        if compute_obj:
            l_obj = self._single_loss(self.obj_loss_fn, obj_preds, obj_targets, batch_size)
            logs["loss_obj"] = float(l_obj.detach().item())
            terms.append(self.w_obj * l_obj)
        if compute_txt:
            l_txt = self._single_loss(self.txt_loss_fn, txt_preds, txt_targets, batch_size)
            logs["loss_txt"] = float(l_txt.detach().item())
            terms.append(self.w_txt * l_txt)
        total = terms[0] if len(terms) == 1 else (terms[0] + terms[1])
        logs["loss_total"] = float(total.detach().item())
        return total, logs


class PyTorchDetector:
    """Runs `UnifiedDualHeadYOLO11n` in PyTorch matching `ONNXDetector.detect`."""

    def __init__(
        self,
        weights: str | Path = "yolo11n.pt",
        checkpoint: str | Path | None = None,
        imgsz: int = 640,
        conf_thres_obj: float = 0.35,
        conf_thres_txt: float = 0.30,
        iou_thres: float = 0.45,
        device: str = "auto",
    ) -> None:
        self.imgsz = int(imgsz)
        self.conf_thres_obj = float(conf_thres_obj)
        self.conf_thres_txt = float(conf_thres_txt)
        self.iou_thres = float(iou_thres)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
        self.runtime_name = f"pytorch_{self.device.type}"

        self.model = UnifiedDualHeadYOLO11n(weights=str(weights)).to(self.device)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
            state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def detect(self, frame_bgr: np.ndarray) -> tuple[list[DetectionBox], list[TextRegionBox]]:
        orig_h, orig_w = frame_bgr.shape[:2]
        lb_bgr, scale, (pad_w, pad_h) = letterbox_image(frame_bgr, new_shape=self.imgsz)
        tensor = torch.from_numpy(cv2.cvtColor(lb_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0

        obj_out, txt_out = self.model(tensor)
        obj_xyxy, obj_conf, obj_cls = decode_head_numpy(obj_out[0].cpu().numpy(), self.conf_thres_obj, self.iou_thres)[0]
        txt_xyxy, txt_conf, _ = decode_head_numpy(txt_out[0].cpu().numpy(), self.conf_thres_txt, self.iou_thres)[0]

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


def verify_onnx_parity(
    model: UnifiedDualHeadYOLO11n,
    onnx_path: Path,
    probe_input: torch.Tensor,
    abs_tol: float = 1e-2,
    iou_tol: float = 0.98,
) -> dict[str, float]:
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(onnx_path))
    model.eval()
    model.set_export_mode(True)
    with torch.no_grad():
        pt_obj, pt_txt = model(probe_input)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_obj, ort_txt = sess.run(["obj_out", "txt_out"], {"images": probe_input.cpu().numpy()})

    def _iou_agree(pt_t: torch.Tensor, ort_a: np.ndarray) -> float:
        pb = decode_head_numpy(pt_t.cpu().numpy(), conf_thres=0.25)[0][0]
        ob = decode_head_numpy(ort_a, conf_thres=0.25)[0][0]
        if len(pb) == 0 and len(ob) == 0:
            return 1.0
        if len(pb) == 0 or len(ob) == 0:
            return 0.0
        return float(np.mean(box_iou_matrix(pb, ob).max(axis=1)))

    metrics = {
        "obj_max_abs_diff": float(np.max(np.abs(pt_obj.cpu().numpy() - ort_obj))),
        "txt_max_abs_diff": float(np.max(np.abs(pt_txt.cpu().numpy() - ort_txt))),
        "obj_box_iou_agreement": _iou_agree(pt_obj, ort_obj),
        "txt_box_iou_agreement": _iou_agree(pt_txt, ort_txt),
    }
    if (
        metrics["obj_max_abs_diff"] > abs_tol
        or metrics["txt_max_abs_diff"] > abs_tol
        or metrics["obj_box_iou_agreement"] < iou_tol
        or metrics["txt_box_iou_agreement"] < iou_tol
    ):
        raise RuntimeError(f"ONNX parity failed: {metrics}")
    return metrics


def export_onnx(
    weights: str | Path = "yolo11n.pt",
    checkpoint: str | Path | None = None,
    onnx_path: str | Path = "exports/dual_head_yolo11n.onnx",
    imgsz: int = 640,
    opset: int = 17,
    check_parity: bool = True,
    probe_image: np.ndarray | None = None,
) -> dict[str, Any]:
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = UnifiedDualHeadYOLO11n(weights=str(weights)).cpu()
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt)
    model.eval()
    model.set_export_mode(True)

    if probe_image is not None:
        lb, _, _ = letterbox_image(probe_image, new_shape=imgsz)
        dummy = torch.from_numpy(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    else:
        dummy = torch.rand((1, 3, imgsz, imgsz), dtype=torch.float32)

    torch.onnx.export(
        model, dummy, str(out_path), input_names=["images"], output_names=["obj_out", "txt_out"],
        opset_version=opset, dynamo=False,
    )
    parity = verify_onnx_parity(model, out_path, dummy) if check_parity else {}
    return {"onnx_path": str(out_path), "size_mb": round(out_path.stat().st_size / (1024**2), 3), "parity": parity}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Export UnifiedDualHeadYOLO11n to FP32 ONNX.")
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("exports/dual_head_yolo11n.onnx"))
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    print(json.dumps(export_onnx(args.weights, args.checkpoint, args.output, args.imgsz), indent=2))
