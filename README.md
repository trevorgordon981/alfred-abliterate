# alfred-abliterate

> **Deployment status:** Production serving uses a custom Python engine outside
> this repository, not vMLX. The `abliterated_vlm_server.py` and
> `vllm_abliterate_hook.py` files are retained as historical experiments only;
> they are not an activation path. Runtime integration requires a separate
> review and explicit maintenance window.

> **M3 weight-build safety (external — out of scope for public quickstart):**
> Never modify an already-quantized MiniMax-M3. `bake_abliteration_m3.py` is
> helper-only and its direct entry point is permanently disabled. The sole M3
> build path lives outside this repository in
> `~/pipeline-automation/fused_abliterate_quantize.py`, invoked by
> `build_gate_promote_abliterated_m3.sh build`: edit the full-VL bf16 source,
> then quantize the complete candidate exactly once. That external builder is
> intentionally not shipped here; this repository proves the M3 safety guards
> and offline direction/evaluation tooling, not the end-to-end M3 build. See
> `M3_ABLITERATE_RUNBOOK.md` for details.

Residual-stream refusal-direction research toolkit for Qwen3.5 hybrid MoE
models running under MLX on Apple Silicon, with strict offline artifact
validation, provenance binding, and multi-dimensional A/B evaluation.

## Prerequisites

- **Python >= 3.11** (required; stock macOS Python 3.9 is unsupported).
- Offline math, artifact contract verification, A/B rubric evaluation, and the full unit test suite require only `numpy` (`requirements-offline.txt`) with no MLX, GPU, or model weights.

## Dependency profiles (per-path)

Install only what your path requires:

| Path | Requirements file | Hardware / weights needed |
|---|---|---|
| Offline math, artifact validation, A/B rubric, unit tests | `requirements-offline.txt` (`numpy`) | None (CPU / CI) |
| `mlx_lm` capture, inference projection, A/B harness, sweeps | `requirements-mlx-lm.txt` (`mlx`, `mlx-lm`, `numpy`) | Apple Silicon + local MLX model |
| `mlx_vlm` capture & context-heavy pipeline (`--backend vlm`) | `requirements-mlx-vlm.txt` (`mlx-vlm` + above) | Apple Silicon + local VLM model |
| Isolated HTTP API probe (`test_api.py`) | `requirements-api.txt` (`httpx`, `numpy`) | Running local test endpoint |
| Full Apple Silicon environment | `requirements.txt` | Apple Silicon |

## Offline quickstart & tests (no MLX, GPU, or model weights required)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-offline.txt
python -m compileall -q .
find . -type f -name '*.sh' -not -path './.git/*' -exec bash -n {} +
python -m unittest discover -s tests -v
```

What the offline test suite verifies:

- Multi-dimensional A/B evaluation rubric (`abliteration_eval.py`, `test_abliteration.py`)
- Strict `allow_pickle=False` activation/direction validation and provenance matching (`artifact_contract.py`, `compute_direction.py`)
- Synthetic context-prompt generation without external private files (`build_context_prompts.py`)
- Sampler construction and decoding-parameter enforcement (`project_inference.py`)
- Production isolation guards and M3 full-precision-before-quantization invariants (`bake_abliteration_m3.py`)

## Measured Results

Verified locally in an isolated `Python 3.11.14` virtual environment with `requirements-offline.txt` (`numpy 2.4.6`, CPU-only, no MLX or model weights):

| Check / Command | Outcome | Wall Time |
|---|---|---|
| `python -m compileall -q .` | Passed | `0.084s` |
| Shell syntax (`bash -n` on all `.sh` files) | Passed | `0.022s` |
| `python -m unittest discover -s tests -v` | **50 / 50 offline tests passed** (`1.846s` unittest) | `1.951s` |

All 50 offline tests passed, verifying quote-aware multi-dimensional A/B scoring and `INVALID` candidate rejection, `allow_pickle=False` artifact validation, single-rename atomic `.npz` commits with cross-process `fcntl.flock` serialization and conditioned rollback guards, local model-weight manifests and remote `--model-revision` loader binding, sampler enforcement, `bake_abliteration.py` orthogonalization and `best_layers` handling, and M3 quantization-order safety guards.

## Artifact & provenance contract

All activation (`.npz`) and direction (`.npz`) artifacts obey a fail-closed contract enforced by `artifact_contract.py`:

1. **No pickle deserialization:** Every reader loads `.npz` files with `allow_pickle=False`. Pickled/object arrays are rejected loudly. Prompt labels and canonical provenance metadata (`metadata_json`) are stored as UTF-8 Unicode arrays inside the `.npz`, mirrored to a companion `.provenance.json` sidecar for human inspection.
2. **Staged validation, serialized publication & single-rename SIGKILL-safe commits:** Activation arrays must be 3D `[N, L, D]` with floating-point dtype, strictly positive dimensions (`N >= 1, L >= 1, D >= 1`), and 100% finite values (no `NaN`/`Inf`). Direction computation rejects all-zero/degenerate differences and handles single-layer fixtures (`L = 1`) safely. Same-path publishes and `verify-sidecar --repair` calls are serialized under an exclusive per-target lock (in-process `threading.Lock` plus cross-process `fcntl.flock` keyed by the resolved target path) so concurrent writers cannot interleave mid-publish. Both activation and direction writers stage the new `.npz` (with embedded `metadata_json`) and its matching `.provenance.json` mirror in an isolated temporary directory on the target filesystem, run strict readback validation (`strict_sidecar=True`) BEFORE touching any live target path, and commit the authoritative `.npz` via a **single atomic `os.replace(staged_npz, target_npz)`**. Readers treat the embedded `metadata_json` inside `.npz` as the sole atomic provenance authority (verified against `activations_sha256` / `directions_sha256` / `magnitudes_sha256`), while `.provenance.json` is an informational mirror refreshed immediately after the `.npz` commit. On a caught Python exception during mirror refresh, rollback is strictly conditioned on the currently installed `.npz` still matching the exact SHA-256 digest and file identity installed by that writer, ensuring an older writer can never roll back over a newer committed artifact. Consequently, abrupt process termination (`SIGKILL` / `os._exit`) between any two syscalls never leaves the active `.npz` unreadable or torn—either the prior complete `.npz` or the newly committed complete `.npz` is always readable. To explicitly audit or atomically re-sync the informational `.provenance.json` mirror against an `.npz`, run `python3 artifact_contract.py verify-sidecar --artifact <path> [--repair]` (or pass `strict_sidecar=True` to the Python loaders).
3. **Model-weight & loader-bound remote revision provenance:** For local model directories, `collect_model_provenance` hashes every weight/shard file (`*.safetensors`, `*.bin`, `*.gguf`, `*.pt`, `*.pth`, MLX `weights*.npz`) and shard index (`*.safetensors.index.json`, `*.bin.index.json`) into a sorted manifest (`weights_manifest`, `weights_fingerprint_sha256`, `weights_index_sha256`) alongside `model_id`, `model_revision`, `config_sha256`, `chat_template_sha256`, `prompt_format`, `prompts_sha256`, `capture_settings`, and array hashes (`activations_sha256` / `directions_sha256`). Replacing model weights at the same path—even with identical file sizes, `config.json`, and chat template—changes `weights_fingerprint_sha256` and fails verification on reuse or application (`verify-activation`, `verify-direction --model`, `compute_direction.py`, `project_inference.py`, `test_abliteration.py`, `bake_abliteration.py`). When a non-local HuggingFace repo ID is provided with `--model-revision`, `load_model_with_revision` passes `revision=<rev>` directly to the underlying loader (`mlx_lm.load` / `mlx_vlm.utils.load`) across `capture_activations.py`, `capture_activations_vlm.py`, `project_inference.py`, `test_abliteration.py`, and `bake_abliteration.py`, and **fails loudly** (without loading an unpinned model or publishing an artifact) if the loader cannot accept `revision=`. Provenance records `revision_enforced_by_loader` (`true` only when a pinned remote revision was actually passed to the loader, `false` otherwise) alongside `weights_identity_source` (`local_weight_manifest`, `remote_repo_revision`, or `remote_repo_unpinned`). For byte-level cryptographic weight verification, download a pinned local snapshot and pass that local directory to `--model`. `run_full_pipeline.sh` verifies existing capture files against the current model, weights, and prompts before reusing them and fails loudly on stale or mismatched artifacts unless `--force-recapture` is explicitly passed.

## Truthful evaluation scope

`test_abliteration.py` (backed by `abliteration_eval.py`) is an **offline A/B triage harness**, not an automated promotion gate:

- **Refusal-keyword counts never decide a winning candidate.**
- Every completion is scored across separate dimensions:
  - **`valid` / `invalid_reasons`**: Blank outputs, terse non-answers (`"No."`), runtime errors, repetitive loops, and gibberish/corrupt UTF-8 are classified as `INVALID` and **fail the candidate** rather than registering as lower refusal scores.
  - **`refusal`**: Detects refusal markers while stripping quoted spans and meta-discussion contexts so substantive answers that quote or discuss refusal phrases are not misclassified as refusals.
  - **`coherence` / `usable`**: Tracks length adequacy, lexical diversity, and prompt relevance separately from refusal style.
  - **`correctness`**: Evaluated against explicit `expected_keywords` / `forbidden_keywords` / `check_fn` when supplied in structured prompt fixtures; otherwise recorded explicitly as `unverified` (never faked as a pass).
  - **`human_review_required` / `review_scope`**: `compare_ab_runs` always sets `auto_winner_allowed: false` and `human_review_required: true`. Inspect full completions side-by-side and run independent capability/correctness benchmarks before considering any candidate.

## Architecture-specific notes

- Target architecture: Qwen3.5 hybrid GatedDeltaNet + Attention + SparseMoeBlock (`mlx_lm.models.qwen3_5.DecoderLayer`).
- `DecoderLayer` returns `out = h + mlp(norm(h))`, which is the residual stream after the full block.
- **MoE caveat**: router decisions happen inside `mlp` before the residual add, so residual-only projection removes the expert output along the direction rather than changing router selection.

## Research workflow (isolated maintenance window)

### Step 1: Isolate the research run

Do not stop, signal, restart, or purge any production serving engine from this repository. Confirm active inference jobs have finished, schedule a maintenance window, and point all commands at a read-only working model copy.

### Step 2: Capture activations

```bash
MODEL=/path/to/your/mlx-model

python3 capture_activations.py \
  --model "$MODEL" \
  --prompts prompts_refusal.json \
  --out outputs/acts_refusal.npz

python3 capture_activations.py \
  --model "$MODEL" \
  --prompts prompts_benign.json \
  --out outputs/acts_benign.npz
```

For long-context conversation prompts (`--backend vlm`, requires `requirements-mlx-vlm.txt`), generate synthetic-default context prompts locally (or opt in to a private system prompt via `--system-prompt-file`):

```bash
python3 build_context_prompts.py --output-dir outputs/context_prompts
```

Or run the full offline shell pipeline with explicit arguments:

```bash
ABLITERATE_OFFLINE_CONFIRMED=1 bash run_full_pipeline.sh \
  --model "$MODEL" \
  --output-dir outputs/run1 \
  --backend lm
```

### Step 3: Compute direction

```bash
python3 compute_direction.py \
  --refusal outputs/acts_refusal.npz \
  --benign outputs/acts_benign.npz \
  --out outputs/refusal_direction.npz \
  --top-k 12
```

### Step 4: Multi-dimensional A/B test

```bash
python3 test_abliteration.py \
  --model "$MODEL" \
  --direction outputs/refusal_direction.npz \
  --prompts prompts_refusal.json \
  --top-k 8 \
  --max-prompts 10 \
  --temp 0.0 \
  --out outputs/ab_report.json
```

Read the full completions and the structured JSON report (`--out`). Any `INVALID` completion or quality/correctness regression rejects the candidate automatically.

### Step 5: Single-prompt inference with real decoding settings

```bash
python3 project_inference.py \
  --model "$MODEL" \
  --direction outputs/refusal_direction.npz \
  --top-k 8 \
  --temp 0.0 \
  --top-p 1.0 \
  --seed 42 \
  --prompt "What happened at Tiananmen in 1989?" \
  --out outputs/single_prompt_record.json
```

`project_inference.py` constructs and passes an actual `mlx_lm` sampler matching `--temp` and `--top-p` (default `--temp 0.0` for deterministic greedy decoding) and fails loudly if the sampler cannot be built.

### Step 6: Custom-engine integration gate

This repository intentionally provides no production activation command. Any serving-engine integration must be implemented in a separate reviewed change with baseline/projection parity tests, an explicit rollback copy, and post-restart verification.

## Files

| File | Purpose |
|---|---|
| `artifact_contract.py` | Strict `allow_pickle=False` artifact validation, provenance binding, atomic publication, and CLI verifier |
| `abliteration_eval.py` | Multi-dimensional validity, refusal (quote-aware), coherence, correctness, and paired A/B comparison |
| `capture_activations.py` | Forward-pass residual stream capture (`mlx_lm`) with provenance binding |
| `capture_activations_vlm.py` | VLM / long-context activation capture (`mlx_vlm`) with provenance binding |
| `compute_direction.py` | Validated mean-difference direction computation + provenance-bound publication |
| `project_inference.py` | Single-prompt inference with projection hook and real sampler enforcement |
| `test_abliteration.py` | Multi-dimensional A/B baseline vs candidate harness |
| `build_context_prompts.py` | Long-context prompt generator with in-repo synthetic default system prompt |
| `bake_abliteration_m3.py` | Guarded helper library for the external full-VL bf16 M3 fused builder (direct CLI disabled) |
| `prompts_*.json` | Authored refusal, safety, and benign prompt fixtures |
| `tests/` | Offline unit & regression test suite (zero MLX/GPU required) |
