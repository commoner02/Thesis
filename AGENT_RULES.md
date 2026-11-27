# Antigravity Workspace Rules — Unified Assistive Vision Thesis (E1–E6)

## Locked Scope
- Build a modular, offline vision pipeline for Raspberry Pi 5 (CPU-only, 8 GB RAM):
  - Shared YOLO11n Backbone + Neck -> Head A (80 COCO objects) + Head B (1-class text_region).
  - Ablation ladder: E1 (separate baselines), E2 (basic unified), E3 (staged training),
    E4 (Kendall uncertainty loss weighting), E5 (lightweight task-specific gated feature refinement),
    E6 (object–text association + selective cropped RapidOCR with use_det=False + 2D layout).
- STRICTLY OUT OF SCOPE (do NOT add unless explicitly asked):
  - Monocular depth, 3D scene graphs, ToF sensors, VLMs/LLMs, TTS/ASR audio, MoE, OBB (until ablation),
    or mandatory video frame-skipping (leave only a clean PipelineController hook for future E7).

## Engineering & Scientific Guardrails
1. Inspect installed library versions (`ultralytics`, `torch`, `rapidocr`, `onnxruntime`, `openvino`)
   before writing custom wrappers—never guess internal Ultralytics module attributes.
2. Never fabricate, hardcode, or simulate benchmark metrics, latency numbers, or mAP scores.
3. Every model/training change MUST include a fast 1-batch CPU/GPU smoke test verifying tensor shapes,
   finite (non-NaN) losses, and exact gradient flow (frozen vs. trainable parameters).
4. Keep training code cleanly runnable on both local Linux machines (smoke tests) and Kaggle/Colab GPUs.
5. Maintain strict modular interfaces (`DualHeadDetector`, `AssociationEngine`, `TextRecognizer`,
   `PipelineController`) so YOLO weights, OCR engines, and inference runtimes stay swappable.
6. LIVING DOCUMENTATION RULE: After completing every milestone, update:
   - `docs/IMPLEMENTATION_LOG.md` (what files were created/edited, design choices, verified test output)
   - `docs/HOW_IT_WORKS.md` (plain-English architecture & data-flow explanation kept in sync with code)
   - `docs/EXPERIMENT_LEDGER.csv` (schema-locked results table; fill only real measured runs)
