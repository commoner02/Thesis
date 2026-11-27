"""Filter a raw COCO YOLO dataset into an assistive indoor subset with deterministic splits."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

from src.data_prep.yolo_io import (
    COCO_NAME_TO_ID,
    list_images,
    load_yaml_config,
    parse_yolo_label_file,
    write_yolo_label_file,
)


def _resolve_target_class_ids(class_names: list[str]) -> set[int]:
    """Map configured COCO class names to canonical 0..79 integer IDs."""
    target_ids: set[int] = set()
    for name in class_names:
        key = name.strip().lower()
        if key not in COCO_NAME_TO_ID:
            raise ValueError(f"Unknown COCO class name in dataset config: {name!r}")
        target_ids.add(COCO_NAME_TO_ID[key])
    return target_ids


def _find_matching_label(
    img_path: Path, raw_images_dir: Path, raw_labels_dir: Path
) -> Path | None:
    """Resolve matching `.txt` label path preserving subdirectory layout or falling back to stem."""
    rel = img_path.relative_to(raw_images_dir)
    candidate = (raw_labels_dir / rel).with_suffix(".txt")
    if candidate.exists():
        return candidate
    flat_candidate = raw_labels_dir / f"{img_path.stem}.txt"
    if flat_candidate.exists():
        return flat_candidate
    return None


def _compute_split_counts(
    total: int, train_ratio: float, val_ratio: float, test_ratio: float
) -> dict[str, int]:
    """Compute exact split sizes summing to `total`."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.6f}")
    n_train = int(round(total * train_ratio))
    n_val = int(round(total * val_ratio))
    # Guarantee total conservation by assigning remainder to test
    if n_train + n_val > total:
        n_val = max(0, total - n_train)
    n_test = total - n_train - n_val
    return {"train": n_train, "val": n_val, "test": n_test}


def prepare_coco_subset(
    raw_images_dir: str | Path,
    raw_labels_dir: str | Path,
    output_dir: str | Path,
    target_classes: list[str],
    max_images: int = 5000,
    seed: int = 42,
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    filter_boxes_to_subset: bool = False,
) -> dict[str, Any]:
    """Filter COCO images containing assistive classes and split into train/val/test."""
    raw_img_root = Path(raw_images_dir)
    raw_lbl_root = Path(raw_labels_dir)
    out_root = Path(output_dir)

    target_ids = _resolve_target_class_ids(target_classes)
    matched_pairs: list[tuple[Path, list[Any]]] = []

    for img_path in list_images(raw_img_root):
        lbl_path = _find_matching_label(img_path, raw_img_root, raw_lbl_root)
        if lbl_path is None:
            continue
        boxes = parse_yolo_label_file(lbl_path)
        if not any(b.class_id in target_ids for b in boxes):
            continue
        kept_boxes = (
            [b for b in boxes if b.class_id in target_ids]
            if filter_boxes_to_subset
            else boxes
        )
        matched_pairs.append((img_path, kept_boxes))

    rng = random.Random(seed)
    rng.shuffle(matched_pairs)
    if max_images > 0:
        matched_pairs = matched_pairs[:max_images]

    counts = _compute_split_counts(len(matched_pairs), *split_ratios)
    split_slices = {
        "train": matched_pairs[: counts["train"]],
        "val": matched_pairs[counts["train"] : counts["train"] + counts["val"]],
        "test": matched_pairs[counts["train"] + counts["val"] :],
    }

    split_summary: dict[str, dict[str, int]] = {}
    used_stems: set[str] = set()

    for split_name, items in split_slices.items():
        img_out_dir = out_root / "images" / split_name
        lbl_out_dir = out_root / "labels_obj" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        box_count = 0
        for img_path, boxes in items:
            stem = img_path.stem
            if stem in used_stems:
                # Disambiguate rare duplicate stems across nested COCO splits
                stem = f"{img_path.parent.name}_{stem}"
            used_stems.add(stem)

            dst_img = img_out_dir / f"{stem}{img_path.suffix.lower()}"
            dst_lbl = lbl_out_dir / f"{stem}.txt"
            shutil.copy2(img_path, dst_img)
            write_yolo_label_file(dst_lbl, boxes)
            box_count += len(boxes)

        split_summary[split_name] = {"images": len(items), "object_boxes": box_count}

    manifest = {
        "seed": seed,
        "max_images": max_images,
        "filter_boxes_to_subset": filter_boxes_to_subset,
        "target_classes": target_classes,
        "total_selected_images": len(matched_pairs),
        "splits": split_summary,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare indoor/assistive COCO subset.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    paths = cfg["paths"]
    subset = cfg["subset"]
    splits = cfg["splits"]

    manifest = prepare_coco_subset(
        raw_images_dir=paths["raw_coco_images"],
        raw_labels_dir=paths["raw_coco_labels"],
        output_dir=paths["output_dir"],
        target_classes=subset["indoor_assistive_classes"],
        max_images=int(subset["max_images"]),
        seed=int(cfg["seed"]),
        split_ratios=(float(splits["train"]), float(splits["val"]), float(splits["test"])),
        filter_boxes_to_subset=bool(subset.get("filter_boxes_to_subset", False)),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
