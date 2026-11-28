"""Train text_only, unified_frozen, unified_joint, or unified_staged models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_prep import load_config
from src.trainer import train_text_only_baseline, train_unified


def main() -> None:
    parser = argparse.ArgumentParser(description="Train text-only baseline or unified dual-head models.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--mode",
        choices=["text_only", "unified_frozen", "unified_joint", "unified_staged"],
        default="unified_staged",
    )
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--baseline-obj-map50", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--no-val", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t_cfg = cfg["training"]
    ds_dir = args.dataset_dir or Path(cfg["dataset"]["output_dir"])
    ckpt_dir = args.checkpoint_dir or (Path(t_cfg["checkpoint_dir"]) / args.mode)
    workers = int(args.num_workers if args.num_workers is not None else t_cfg.get("num_workers", 4))
    cache_in_ram = False if args.no_cache else bool(t_cfg.get("cache_in_ram", False))

    if args.mode == "text_only":
        best_pt = train_text_only_baseline(
            dataset_dir=ds_dir,
            weights=str(t_cfg["weights"]),
            epochs=args.epochs or int(t_cfg["epochs"]),
            batch_size=args.batch_size or int(t_cfg["batch_size"]),
            imgsz=int(t_cfg["imgsz"]),
            lr0=float(t_cfg["lr"]),
            output_dir=ckpt_dir,
            device_str=args.device,
            workers=workers,
        )
        print(f"Text-only best weights saved: {best_pt}")
        return

    summary = train_unified(
        dataset_dir=ds_dir,
        mode=args.mode,
        weights=str(t_cfg["weights"]),
        imgsz=int(t_cfg["imgsz"]),
        batch_size=args.batch_size or int(t_cfg["batch_size"]),
        epochs=args.epochs or int(t_cfg["epochs"]),
        stage1_epochs=int(t_cfg["stage1_epochs"]),
        stage2_epochs=int(t_cfg["stage2_epochs"]),
        warmup_epochs=int(t_cfg["warmup_epochs"]),
        lr=float(t_cfg["lr"]),
        lr_head_b_stage1=float(t_cfg["lr_head_b_stage1"]),
        lr_backbone_and_head_a=float(t_cfg["lr_backbone_and_head_a"]),
        lr_head_b_stage2=float(t_cfg["lr_head_b_stage2"]),
        weight_decay=float(t_cfg["weight_decay"]),
        checkpoint_dir=ckpt_dir,
        resume_from=args.resume,
        device_str=args.device,
        baseline_obj_map50=args.baseline_obj_map50,
        run_val=not args.no_val,
        max_steps=args.max_steps,
        num_workers=workers,
        cache_in_ram=cache_in_ram,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
