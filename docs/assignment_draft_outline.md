# Assignment / Workshop Paper Outline: RoboFAC-Eval

1. **Title & Abstract:** Silent manipulation failures, limits of surface-text metrics, low-VRAM QLoRA adaptation, and two-stage evaluation.
2. **Introduction:** Failure awareness, actionable recovery, and why failed-episode-only overlap plus calibrated judging matter.
3. **Methodology:** Uniform vs. end-weighted keyframe sampling, the structured `Status | Failure Type | Correction` contract, and 4-bit QLoRA with prompt-token masking (`-100`).
4. **Experimental Setup:** RoboFAC dataset splits (grouped by trajectory ID), hardware/VRAM notes, label normalization, and `judge_cache.jsonl`.
5. **Results & Ablations:** Zero-shot vs. QLoRA tables, `paper_assets/figures/cm_status.png`, `cm_failure_type.png`, and sampling ablations.
6. **Human Validation & Limitations:** Quadratic-weighted κ, binary κ, Spearman ρ, mean bias (`LLM - Human`), no closed-loop execution, and synthetic-fallback separation.
7. **Future Work:** Closed-loop VLA retries, multimodal judges, multi-rater physics gating, and calibrated abstention.
