"""Joint object + text dataset and standalone/unified training routines."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, get_worker_info

from src.data_prep import COCO_NAMES, YoloBox, list_images, parse_yolo_labels
from src.metrics import evaluate_object_detections, evaluate_text_regions
from src.model import DualHeadLoss, UnifiedDualHeadYOLO11n
from src.pipeline import DetectionBox, TextRegionBox, decode_head_numpy, letterbox_image, unletterbox_boxes


def _transform_boxes(
    boxes: list[YoloBox], orig_w: int, orig_h: int, scale: float, pad_w: float, pad_h: float, imgsz: int
) -> tuple[np.ndarray, np.ndarray]:
    if not boxes:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    cls_ids = np.array([b.class_id for b in boxes], dtype=np.int64)
    out = np.zeros((len(boxes), 4), dtype=np.float32)
    for i, b in enumerate(boxes):
        out[i] = [
            float(np.clip((b.xc * orig_w * scale + pad_w) / imgsz, 0.0, 1.0)),
            float(np.clip((b.yc * orig_h * scale + pad_h) / imgsz, 0.0, 1.0)),
            float(np.clip((b.w * orig_w * scale) / imgsz, 1e-4, 1.0)),
            float(np.clip((b.h * orig_h * scale) / imgsz, 1e-4, 1.0)),
        ]
    return cls_ids, out


class JointDetectionDataset(Dataset):
    """Loads paired images, `labels_obj/` (0..79) and `labels_txt/` (0) in 640x640 letterbox space."""

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str = "train",
        imgsz: int = 640,
        augment: bool = False,
        seed: int = 42,
        cache_in_ram: bool = False,
    ) -> None:
        self.root = Path(dataset_dir)
        self.imgsz = int(imgsz)
        self.augment = augment
        self._seed = int(seed)
        self._rng: random.Random | None = None
        self.img_dir = self.root / "images" / split
        self.obj_dir = self.root / "labels_obj" / split
        self.txt_dir = self.root / "labels_txt" / split
        self.image_paths = list_images(self.img_dir)
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {self.img_dir}")

        self._img_cache: torch.Tensor | None = None
        self._meta_cache: list[tuple[int, int, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if cache_in_ram:
            est_bytes = len(self.image_paths) * self.imgsz * self.imgsz * 3
            if psutil.virtual_memory().available >= est_bytes * 2.5:
                buf = torch.empty((len(self.image_paths), self.imgsz, self.imgsz, 3), dtype=torch.uint8)
                for idx in range(len(self.image_paths)):
                    lb, oh, ow, sc, pw, ph, oc, ob, tc, tb = self._load_sample(idx)
                    buf[idx].copy_(torch.from_numpy(lb))
                    self._meta_cache.append((oh, ow, sc, pw, ph, oc, ob, tc, tb))
                self._img_cache = buf.share_memory_()

    def _load_sample(
        self, index: int
    ) -> tuple[np.ndarray, int, int, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self.image_paths[index]
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"Unreadable image: {p}")
        oh, ow = img.shape[:2]
        lb, sc, (pw, ph) = letterbox_image(img, new_shape=self.imgsz)
        oc, ob = _transform_boxes(parse_yolo_labels(self.obj_dir / f"{p.stem}.txt"), ow, oh, sc, pw, ph, self.imgsz)
        tc, tb = _transform_boxes(parse_yolo_labels(self.txt_dir / f"{p.stem}.txt"), ow, oh, sc, pw, ph, self.imgsz)
        return lb, oh, ow, sc, pw, ph, oc, ob, tc, tb

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self._rng is None:
            wi = get_worker_info()
            self._rng = random.Random(self._seed + (wi.id + 1 if wi is not None else 0))

        if self._img_cache is not None:
            oh, ow, sc, pw, ph, oc, ob, tc, tb = self._meta_cache[index]
            lb = self._img_cache[index].numpy().copy() if self.augment else self._img_cache[index].numpy()
            obj_c, obj_b = oc, (ob.copy() if self.augment else ob)
            txt_c, txt_b = tc, (tb.copy() if self.augment else tb)
        else:
            lb, oh, ow, sc, pw, ph, obj_c, obj_b, txt_c, txt_b = self._load_sample(index)

        if self.augment:
            if self._rng.random() < 0.5:
                lb = np.fliplr(lb).copy()
                if len(obj_b):
                    obj_b[:, 0] = 1.0 - obj_b[:, 0]
                if len(txt_b):
                    txt_b[:, 0] = 1.0 - txt_b[:, 0]
            alpha, beta = self._rng.uniform(0.9, 1.1), self._rng.uniform(-10.0, 10.0)
            lb = np.clip(lb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        tensor = torch.from_numpy(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous().float() / 255.0
        return {
            "img": tensor,
            "obj_cls": torch.from_numpy(obj_c), "obj_bboxes": torch.from_numpy(obj_b),
            "txt_cls": torch.from_numpy(txt_c), "txt_bboxes": torch.from_numpy(txt_b),
            "orig_hw": (oh, ow), "letterbox": (sc, pw, ph), "stem": self.image_paths[index].stem,
        }


def joint_collate_fn(items: list[dict[str, Any]]) -> dict[str, Any]:
    def _pack(ck: str, bk: str) -> dict[str, torch.Tensor]:
        bi, cs, bs = [], [], []
        for i, s in enumerate(items):
            if len(s[ck]):
                bi.append(torch.full((len(s[ck]),), i, dtype=torch.float32))
                cs.append(s[ck].float())
                bs.append(s[bk].float())
        if not cs:
            return {"batch_idx": torch.zeros((0,)), "cls": torch.zeros((0,)), "bboxes": torch.zeros((0, 4))}
        return {"batch_idx": torch.cat(bi), "cls": torch.cat(cs), "bboxes": torch.cat(bs)}

    return {
        "img": torch.stack([s["img"] for s in items]),
        "obj_batch": _pack("obj_cls", "obj_bboxes"),
        "txt_batch": _pack("txt_cls", "txt_bboxes"),
        "orig_hw": [s["orig_hw"] for s in items],
        "letterbox": [s["letterbox"] for s in items],
    }


def _warmup_cosine(optimizer: torch.optim.Optimizer, total_e: int, warmup_e: int = 0) -> torch.optim.lr_scheduler.LambdaLR:
    def _fn(ep: int) -> float:
        if warmup_e > 0 and ep < warmup_e:
            return float(ep + 1) / float(warmup_e)
        prog = min(1.0, max(0.0, float(ep - warmup_e) / float(max(1, total_e - warmup_e))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_fn)


def _train_epoch(
    model: UnifiedDualHeadYOLO11n,
    loss_fn: DualHeadLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    compute_obj: bool,
    scaler: torch.amp.GradScaler | None = None,
    max_steps: int | None = None,
) -> dict[str, float]:
    model.train()
    use_amp = device.type == "cuda" and scaler is not None
    sums = {"loss_total": 0.0, "loss_obj": 0.0, "loss_txt": 0.0}
    steps = 0
    for idx, batch in enumerate(loader):
        if max_steps is not None and idx >= max_steps:
            break
        imgs = batch["img"].to(device, non_blocking=True)
        ob = {k: v.to(device, non_blocking=True) for k, v in batch["obj_batch"].items()}
        tb = {k: v.to(device, non_blocking=True) for k, v in batch["txt_batch"].items()}

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            o_p, t_p = model(imgs)
            loss, logs = loss_fn(o_p, t_p, ob, tb, imgs.shape[0], compute_obj=compute_obj, compute_txt=True)

        trainable = [p for p in model.parameters() if p.requires_grad]
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 10.0)
            optimizer.step()

        for k in sums:
            sums[k] += logs[k]
        steps += 1
    return {k: v / float(max(1, steps)) for k, v in sums.items()}


@torch.no_grad()
def evaluate_val(
    model: UnifiedDualHeadYOLO11n,
    val_loader: DataLoader,
    device: torch.device,
    imgsz: int = 640,
    baseline_obj_map50: float | None = None,
    max_batches: int | None = None,
    cached_obj_metrics: dict[str, float] | None = None,
) -> dict[str, float | None]:
    model.eval()
    eval_obj = cached_obj_metrics is None
    gt_o, pr_o, gt_t, pr_t, areas = [], [], [], [], []
    for bi, batch in enumerate(val_loader):
        if max_batches is not None and bi >= max_batches:
            break
        imgs = batch["img"].to(device, non_blocking=True)
        oo, to = model(imgs)
        od = decode_head_numpy(oo[0].cpu().numpy(), conf_thres=0.01, iou_thres=0.45) if eval_obj else None
        td = decode_head_numpy(to[0].cpu().numpy(), conf_thres=0.01, iou_thres=0.45)

        for i in range(imgs.shape[0]):
            oh, ow = batch["orig_hw"][i]
            sc, pw, ph = batch["letterbox"][i]
            areas.append(float(oh * ow))

            def _gt(bd: dict[str, torch.Tensor], is_txt: bool) -> list[Any]:
                m = bd["batch_idx"] == float(i)
                if not torch.any(m):
                    return []
                out = []
                for cf, (xc, yc, w, h) in zip(bd["cls"][m].tolist(), bd["bboxes"][m].numpy()):
                    lx1, ly1 = (xc - 0.5 * w) * imgsz, (yc - 0.5 * h) * imgsz
                    lx2, ly2 = (xc + 0.5 * w) * imgsz, (yc + 0.5 * h) * imgsz
                    xy = tuple(float(v) for v in unletterbox_boxes(np.array([[lx1, ly1, lx2, ly2]]), sc, pw, ph, oh, ow)[0])
                    out.append(TextRegionBox(xy, 1.0) if is_txt else DetectionBox(xy, 1.0, int(cf), COCO_NAMES.get(int(cf), str(int(cf)))))
                return out

            gt_t.append(_gt(batch["txt_batch"], True))
            t_raw = unletterbox_boxes(td[i][0], sc, pw, ph, oh, ow)
            pr_t.append([TextRegionBox(tuple(float(v) for v in t_raw[k]), float(td[i][1][k])) for k in range(len(t_raw))])
            if eval_obj and od is not None:
                gt_o.append(_gt(batch["obj_batch"], False))
                o_raw = unletterbox_boxes(od[i][0], sc, pw, ph, oh, ow)
                pr_o.append([DetectionBox(tuple(float(v) for v in o_raw[k]), float(od[i][1][k]), int(od[i][2][k]), COCO_NAMES.get(int(od[i][2][k]), str(int(od[i][2][k])))) for k in range(len(o_raw))])

    om = cached_obj_metrics if cached_obj_metrics is not None else evaluate_object_detections(gt_o, pr_o, conf_thres=0.25, compute_map50_95=False)
    tm = evaluate_text_regions(gt_t, pr_t, areas, conf_thres=0.25)
    return {
        "obj_map50": om["obj_map50"],
        "obj_precision": om["obj_precision"],
        "obj_recall": om["obj_recall"],
        "obj_f1": om["obj_f1"],
        "txt_map50": tm["txt_map50"],
        "txt_precision": tm["txt_precision"],
        "txt_recall": tm["txt_recall"],
        "txt_f1": tm["txt_f1"],
        "txt_small_recall": tm["txt_small_recall"],
        "delta_obj_map50": (om["obj_map50"] - float(baseline_obj_map50)) if baseline_obj_map50 is not None else None,
    }


def train_text_only_baseline(
    dataset_dir: str | Path,
    weights: str = "yolo11n.pt",
    epochs: int = 50,
    batch_size: int = 16,
    imgsz: int = 640,
    lr0: float = 1e-3,
    output_dir: str | Path = "checkpoints/text_only",
    device_str: str = "auto",
    workers: int = 2,
) -> Path:
    """Train standalone single-task YOLO11n on `labels_txt/` via a clean non-destructive view."""
    from ultralytics import YOLO

    ds_root = Path(dataset_dir)
    staging = ds_root.parent / "text_only_view"
    if staging.exists():
        shutil.rmtree(staging)
    for sp in ("train", "val", "test"):
        si, sl = (ds_root / "images" / sp).resolve(), (ds_root / "labels_txt" / sp).resolve()
        if not si.exists() or not sl.exists():
            continue
        di, dl = staging / "images" / sp, staging / "labels" / sp
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        for src_dir, dst_dir in ((si, di), (sl, dl)):
            for f in src_dir.iterdir():
                if not f.is_file():
                    continue
                dst = dst_dir / f.name
                try:
                    os.link(f, dst)
                except OSError:
                    shutil.copy2(f, dst)

    yaml_path = staging / "data_text_only.yaml"
    yaml_path.write_text(
        yaml.safe_dump({"path": str(staging.resolve()), "train": "images/train", "val": "images/val", "names": {0: "text_region"}}, sort_keys=False),
        encoding="utf-8",
    )
    train_dev = (0 if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    res = YOLO(weights).train(data=str(yaml_path), imgsz=imgsz, epochs=epochs, batch=batch_size, lr0=lr0, device=train_dev, workers=workers, project=str(output_dir), name="run", exist_ok=True, verbose=False)
    best = Path(res.save_dir) / "weights" / "best.pt"
    return best if best.exists() else Path(res.save_dir) / "weights" / "last.pt"


def train_unified(
    dataset_dir: str | Path,
    mode: str = "unified_staged",
    weights: str = "yolo11n.pt",
    imgsz: int = 640,
    batch_size: int = 16,
    epochs: int = 50,
    stage1_epochs: int = 15,
    stage2_epochs: int = 35,
    warmup_epochs: int = 2,
    lr: float = 1e-3,
    lr_head_b_stage1: float = 1e-3,
    lr_backbone_and_head_a: float = 1e-4,
    lr_head_b_stage2: float = 5e-4,
    weight_decay: float = 5e-4,
    checkpoint_dir: str | Path = "checkpoints",
    resume_from: str | Path | None = None,
    device_str: str = "auto",
    baseline_obj_map50: float | None = None,
    run_val: bool = True,
    max_steps: int | None = None,
    max_val_batches: int | None = None,
    num_workers: int = 0,
    cache_in_ram: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train `UnifiedDualHeadYOLO11n` in `unified_frozen`, `unified_joint`, or `unified_staged` mode."""
    if mode not in {"unified_frozen", "unified_joint", "unified_staged"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if device_str == "auto" and torch.cuda.is_available() else ("cpu" if device_str == "auto" else device_str))

    model = UnifiedDualHeadYOLO11n(weights=weights, freeze_base=(mode != "unified_joint")).to(device)
    loss_fn = DualHeadLoss(model).to(device)
    loader_kw: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": int(num_workers),
        "pin_memory": device.type == "cuda",
        "persistent_workers": int(num_workers) > 0,
        "collate_fn": joint_collate_fn,
    }
    train_ds = JointDetectionDataset(dataset_dir, split="train", imgsz=imgsz, augment=True, seed=seed, cache_in_ram=cache_in_ram)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)

    val_loader = None
    if run_val and (Path(dataset_dir) / "images" / "val").exists():
        val_ds = JointDetectionDataset(dataset_dir, split="val", imgsz=imgsz, augment=False, seed=seed, cache_in_ram=cache_in_ram)
        val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    ckpt_root = Path(checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    history: list[dict[str, Any]] = []
    best_metric = -1e9

    def _save(fname: str, stage: int, ep: int, opt: torch.optim.Optimizer, sched: Any) -> None:
        torch.save(
            {
                "mode": mode, "stage": stage, "epoch": ep,
                "model_state": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "scheduler_state": sched.state_dict() if sched is not None else None,
                "history": history, "best_metric": best_metric,
            },
            ckpt_root / fname,
        )

    resume_ckpt = None
    if resume_from is not None and Path(resume_from).exists():
        resume_ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state"])
        history = list(resume_ckpt.get("history", []))
        best_metric = float(resume_ckpt.get("best_metric", -1e9))

    stages: list[tuple[int, int, bool]]
    if mode == "unified_frozen":
        stages = [(1, epochs, False)]
    elif mode == "unified_joint":
        stages = [(2, epochs, True)]
    else:
        stages = [(1, stage1_epochs, False), (2, stage2_epochs, True)]

    start_stage_idx = int(resume_ckpt["stage"]) if resume_ckpt is not None else stages[0][0]
    for stage_id, n_ep, unfreeze in stages:
        if n_ep <= 0 or stage_id < start_stage_idx:
            continue
        start_ep = (int(resume_ckpt["epoch"]) + 1) if (resume_ckpt is not None and int(resume_ckpt["stage"]) == stage_id) else 1
        if start_ep > n_ep:
            resume_ckpt = None
            continue

        if unfreeze:
            model.unfreeze_all()
            base_p = [p for m in (model.backbone_neck, model.head_a) for p in m.parameters() if p.requires_grad]
            hb_p = [p for p in model.head_b.parameters() if p.requires_grad]
            if mode == "unified_staged":
                opt = torch.optim.AdamW([
                    {"params": base_p, "lr": lr_backbone_and_head_a, "weight_decay": weight_decay},
                    {"params": hb_p, "lr": lr_head_b_stage2, "weight_decay": weight_decay},
                ])
            else:
                opt = torch.optim.AdamW(base_p + hb_p, lr=lr, weight_decay=weight_decay)
            sched = _warmup_cosine(opt, n_ep, warmup_e=(warmup_epochs if mode == "unified_staged" else 0))
        else:
            model.freeze_backbone_and_head_a()
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=(lr_head_b_stage1 if mode == "unified_staged" else lr), weight_decay=weight_decay)
            sched = _warmup_cosine(opt, n_ep, warmup_e=warmup_epochs)

        if resume_ckpt is not None and int(resume_ckpt["stage"]) == stage_id:
            opt.load_state_dict(resume_ckpt["optimizer_state"])
            if resume_ckpt.get("scheduler_state") is not None:
                sched.load_state_dict(resume_ckpt["scheduler_state"])
            resume_ckpt = None

        cached_frozen_obj: dict[str, float] | None = None
        for ep in range(start_ep, n_ep + 1):
            logs = _train_epoch(model, loss_fn, train_loader, opt, device, compute_obj=unfreeze, scaler=scaler, max_steps=max_steps)
            sched.step()
            val_m = evaluate_val(model, val_loader, device, imgsz, baseline_obj_map50, max_val_batches, cached_obj_metrics=(None if unfreeze else cached_frozen_obj)) if val_loader else {}
            if not unfreeze and val_m and cached_frozen_obj is None:
                cached_frozen_obj = {k: float(val_m[k]) for k in ("obj_map50", "obj_precision", "obj_recall", "obj_f1")}
            score = (
                float(val_m["txt_map50"]) if (not unfreeze and val_m.get("txt_map50") is not None)
                else (0.5 * (float(val_m["obj_map50"]) + float(val_m["txt_map50"])) if (unfreeze and val_m.get("obj_map50") is not None and val_m.get("txt_map50") is not None) else -logs["loss_total"])
            )
            entry = {"stage": stage_id, "epoch": ep, **logs, **val_m}
            history.append(entry)
            val_str = ""
            if val_m:
                val_str = (
                    f" | obj_mAP50={val_m['obj_map50']:.4f}"
                    f" | txt_mAP50={val_m['txt_map50']:.4f}"
                    f" (P={val_m['txt_precision']:.3f}, R={val_m['txt_recall']:.3f}, F1={val_m['txt_f1']:.3f})"
                )
            print(f"[{mode} S{stage_id}] Epoch {ep}/{n_ep} | total={logs['loss_total']:.4f} | obj={logs['loss_obj']:.4f} | txt={logs['loss_txt']:.4f}{val_str}")
            if score > best_metric:
                best_metric = score
                _save("best_stage1.pt" if (mode == "unified_staged" and stage_id == 1) else "best.pt", stage_id, ep, opt, sched)
            _save("last.pt", stage_id, ep, opt, sched)

    summary = {"mode": mode, "device": str(device), "param_audit": model.parameter_audit(), "history": history, "last_checkpoint": str(ckpt_root / "last.pt")}
    (ckpt_root / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
