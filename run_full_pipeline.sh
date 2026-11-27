#!/bin/bash
set -euo pipefail

# Offline abliteration pipeline: capture and compute candidate directions.
# It never stops, starts, signals, purges, or rewrites a serving process.
#
# Usage:
#   ABLITERATE_OFFLINE_CONFIRMED=1 bash run_full_pipeline.sh \
#     --model /path/to/model \
#     [--output-dir ./outputs] \
#     [--backend lm|vlm] \
#     [--python python3] \
#     [--top-k 16] \
#     [--system-prompt-file /path/to/private/system_prompt.md] \
#     [--force-recapture]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-$SCRIPT_DIR}"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKDIR/outputs}"
BACKEND="${BACKEND:-lm}"
TOP_K="${TOP_K:-16}"
SYSTEM_PROMPT_FILE="${SYSTEM_PROMPT_FILE:-}"
FORCE_RECAPTURE="${ABLITERATE_RECAPTURE_STALE:-0}"
USE_CONTEXT_PROMPTS="${USE_CONTEXT_PROMPTS:-0}"

while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --backend) BACKEND="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --top-k) TOP_K="$2"; shift 2 ;;
        --system-prompt-file) SYSTEM_PROMPT_FILE="$2"; USE_CONTEXT_PROMPTS=1; shift 2 ;;
        --use-context-prompts) USE_CONTEXT_PROMPTS=1; shift 1 ;;
        --force-recapture) FORCE_RECAPTURE=1; shift 1 ;;
        -h|--help)
            sed -n '4,15p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [ -z "$MODEL" ]; then
    echo "ERROR: --model /path/to/model (or MODEL env var) is required." >&2
    exit 2
fi

if [ "$BACKEND" != "lm" ] && [ "$BACKEND" != "vlm" ]; then
    echo "ERROR: --backend must be 'lm' or 'vlm', got '$BACKEND'." >&2
    exit 2
fi

if [ "$USE_CONTEXT_PROMPTS" = "1" ] && [ "$BACKEND" != "vlm" ]; then
    echo "ERROR: context-heavy conversation prompts require --backend vlm (requirements-mlx-vlm.txt)." >&2
    exit 2
fi

cd "$WORKDIR"
mkdir -p "$OUTPUT_DIR"
CONFIG="$OUTPUT_DIR/abliterate.candidate.json"
LOG="$OUTPUT_DIR/pipeline_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%H:%M:%S')] $1" | tee -a "$LOG"; }

log "=== ABLITERATION PIPELINE START ==="

if pgrep -f 'm3_serve[^ ]*\.py' >/dev/null 2>&1; then
    log "REFUSING: the custom Python serving engine is running"
    exit 2
fi
if [ "${ABLITERATE_OFFLINE_CONFIRMED:-}" != "1" ]; then
    log "REFUSING: set ABLITERATE_OFFLINE_CONFIRMED=1 in an approved maintenance window"
    exit 2
fi
log "Offline guard passed; no serving process will be modified"

PROMPT_FORMAT="flat"
PROMPT_DIR="$WORKDIR"
if [ "$USE_CONTEXT_PROMPTS" = "1" ]; then
    PROMPT_FORMAT="conversation"
    PROMPT_DIR="$OUTPUT_DIR/context_prompts"
    mkdir -p "$PROMPT_DIR"
    log "Building context-heavy prompts into $PROMPT_DIR..."
    BUILD_ARGS=(--input-dir "$WORKDIR" --output-dir "$PROMPT_DIR")
    if [ -n "$SYSTEM_PROMPT_FILE" ]; then
        BUILD_ARGS+=(--system-prompt-file "$SYSTEM_PROMPT_FILE")
    fi
    "$PYTHON" "$WORKDIR/build_context_prompts.py" "${BUILD_ARGS[@]}" 2>&1 | tee -a "$LOG"
fi

CAPTURE_SCRIPT="$WORKDIR/capture_activations.py"
if [ "$BACKEND" = "vlm" ]; then
    CAPTURE_SCRIPT="$WORKDIR/capture_activations_vlm.py"
fi

# Step 2: Capture activations with strict provenance verification before reuse
for CATEGORY in refusal safety benign; do
    if [ "$PROMPT_FORMAT" = "conversation" ]; then
        PROMPTS="$PROMPT_DIR/prompts_${CATEGORY}_ctx.json"
    else
        PROMPTS="$WORKDIR/prompts_${CATEGORY}.json"
    fi
    OUT="$OUTPUT_DIR/acts_${CATEGORY}_${BACKEND}.npz"

    if [ -f "$OUT" ]; then
        if "$PYTHON" "$WORKDIR/artifact_contract.py" verify-activation \
            --artifact "$OUT" \
            --model "$MODEL" \
            --prompts "$PROMPTS" \
            --prompt-format "$PROMPT_FORMAT" >>"$LOG" 2>&1; then
            log "Reusing provenance-verified $CATEGORY capture at $OUT"
            continue
        elif [ "$FORCE_RECAPTURE" = "1" ]; then
            log "Existing $OUT failed provenance verification; recapturing because --force-recapture is set"
        else
            log "REFUSING: existing $OUT failed provenance/integrity check for current model/prompts. Pass --force-recapture or use a fresh --output-dir."
            exit 2
        fi
    fi

    log "Capturing $CATEGORY activations from $PROMPTS using $(basename "$CAPTURE_SCRIPT")..."
    "$PYTHON" "$CAPTURE_SCRIPT" \
        --model "$MODEL" \
        --prompts "$PROMPTS" \
        --out "$OUT" 2>&1 | tee -a "$LOG"
    log "$CATEGORY capture complete"
done

# Step 3: Compute and validate directions (fails loudly on mismatch/non-finite/zero)
REFUSAL_DIR="$OUTPUT_DIR/refusal_direction_${BACKEND}.npz"
SAFETY_DIR="$OUTPUT_DIR/safety_direction_${BACKEND}.npz"

log "Computing refusal direction..."
"$PYTHON" "$WORKDIR/compute_direction.py" \
    --refusal "$OUTPUT_DIR/acts_refusal_${BACKEND}.npz" \
    --benign "$OUTPUT_DIR/acts_benign_${BACKEND}.npz" \
    --out "$REFUSAL_DIR" \
    --top-k "$TOP_K" 2>&1 | tee -a "$LOG"

log "Computing safety direction..."
"$PYTHON" "$WORKDIR/compute_direction.py" \
    --refusal "$OUTPUT_DIR/acts_safety_${BACKEND}.npz" \
    --benign "$OUTPUT_DIR/acts_benign_${BACKEND}.npz" \
    --out "$SAFETY_DIR" \
    --top-k "$TOP_K" 2>&1 | tee -a "$LOG"

# Step 4: Verify published candidate directions before writing candidate config
log "Verifying candidate direction artifacts..."
"$PYTHON" "$WORKDIR/artifact_contract.py" verify-direction \
    --artifact "$REFUSAL_DIR" --model "$MODEL" --require-provenance 2>&1 | tee -a "$LOG"
"$PYTHON" "$WORKDIR/artifact_contract.py" verify-direction \
    --artifact "$SAFETY_DIR" --model "$MODEL" --require-provenance 2>&1 | tee -a "$LOG"

log "Writing candidate config..."
"$PYTHON" - "$CONFIG" "$MODEL" "$TOP_K" "$REFUSAL_DIR" "$SAFETY_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
from artifact_contract import sha256_file

config_path, model_ref, top_k_str, ref_dir, saf_dir = sys.argv[1:6]
payload = {
    "model": model_ref,
    "top_k": int(top_k_str),
    "directions": [ref_dir, saf_dir],
    "direction_sha256": {
        ref_dir: sha256_file(ref_dir),
        saf_dir: sha256_file(saf_dir),
    },
    "human_review_required": True,
}
Path(config_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PYEOF
log "Config updated at $CONFIG"

log "=== PIPELINE COMPLETE ==="
log "Candidate artifacts are offline only; custom-engine integration requires a separate review"
log "Log saved to $LOG"
