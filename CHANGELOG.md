# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-11-27

### Added
- **Residual-stream refusal-direction toolkit for Qwen3.5 hybrid MoE on MLX (`capture_activations.py`, `capture_activations_vlm.py`, `compute_direction.py`, `project_inference.py`, `bake_abliteration.py`, `run_full_pipeline.sh`):**
  - Residual-stream activation capture for both `mlx_lm` and `mlx_vlm` backends, validated mean-difference direction computation, single-prompt projected inference with real sampler enforcement, and offline weight orthogonalization.
  - Long-context synthetic prompt generator (`build_context_prompts.py`) with an in-repo default system prompt and curated refusal/safety/benign prompt fixtures (`prompts_*.json`).
- **Fail-closed artifact & provenance contract (`artifact_contract.py`):**
  - Strict `allow_pickle=False` loading of `.npz` artifacts with embedded UTF-8 `metadata_json` provenance and `.provenance.json` sidecar verification/repair (`verify-sidecar`).
  - Single-rename SIGKILL-safe `.npz` publication serialized under per-target in-process and cross-process (`fcntl.flock`) locks with conditioned rollback protection.
  - Full local model-weight manifest hashing (`weights_fingerprint_sha256`) and loader-enforced remote `--model-revision` binding across capture, inference, evaluation, and baking scripts.
- **Multi-dimensional offline A/B triage rubric (`abliteration_eval.py`, `test_abliteration.py`):**
  - Separate scoring of output validity, quote-aware refusal detection, coherence/usability, and explicit fixture-backed correctness (`auto_winner_allowed: false`, `human_review_required: true`).
- **Safety guards & offline verification:**
  - Permanently disabled direct quantized M3 baking entry point (`bake_abliteration_m3.py`) enforcing the full-precision-before-quantization invariant, plus production serving isolation guards.
  - 50 CPU-only offline unit tests (`requirements-offline.txt`), syntax checks, and GitHub Actions CI.
  - Explicit `Python >= 3.11` prerequisites and verified measured results in `README.md`.
