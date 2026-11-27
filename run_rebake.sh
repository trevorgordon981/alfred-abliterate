#!/bin/bash
set -euo pipefail

# Offline Qwen3.5 MLX bake helper (NOT for MiniMax-M3; see M3_ABLITERATE_RUNBOOK.md).
# Usage:
#   ABLITERATE_OFFLINE_CONFIRMED=1 MODEL=/path/to/model OUT_MODEL=/path/to/out bash run_rebake.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-$SCRIPT_DIR}"
PYTHON="${PYTHON:-python3}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKDIR/outputs/rebake}"
MODEL="${MODEL:-}"
OUT_MODEL="${OUT_MODEL:-}"

cd "$WORKDIR"

if pgrep -f 'm3_serve[^ ]*\.py' >/dev/null 2>&1; then
  echo "REFUSING: the custom Python serving engine is running" >&2
  exit 2
fi
if [ "${ABLITERATE_OFFLINE_CONFIRMED:-}" != "1" ]; then
  echo "REFUSING: set ABLITERATE_OFFLINE_CONFIRMED=1 in an approved maintenance window" >&2
  exit 2
fi
if [ -z "$MODEL" ] || [ -z "$OUT_MODEL" ]; then
  echo "REFUSING: set MODEL=/path/to/model and OUT_MODEL=/path/to/output_model" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"

echo "=== Step 1a: Capture safety activations ==="
"$PYTHON" capture_activations.py \
  --model "$MODEL" \
  --prompts prompts_safety.json \
  --out "$OUTPUT_DIR/acts_safety.npz"

echo ""
echo "=== Step 1b: Capture benign activations ==="
"$PYTHON" capture_activations.py \
  --model "$MODEL" \
  --prompts prompts_benign.json \
  --out "$OUTPUT_DIR/acts_benign.npz"

echo ""
echo "=== Step 2a: Compute safety direction ==="
"$PYTHON" compute_direction.py \
  --refusal "$OUTPUT_DIR/acts_safety.npz" \
  --benign "$OUTPUT_DIR/acts_benign.npz" \
  --out "$OUTPUT_DIR/safety_direction.npz" \
  --top-k 16

echo ""
echo "=== Step 2b: Capture refusal (PRC) activations ==="
"$PYTHON" capture_activations.py \
  --model "$MODEL" \
  --prompts prompts_refusal.json \
  --out "$OUTPUT_DIR/acts_refusal.npz"

echo ""
echo "=== Step 2c: Compute refusal direction ==="
"$PYTHON" compute_direction.py \
  --refusal "$OUTPUT_DIR/acts_refusal.npz" \
  --benign "$OUTPUT_DIR/acts_benign.npz" \
  --out "$OUTPUT_DIR/refusal_direction.npz" \
  --top-k 16

echo ""
echo "=== Step 3: Bake abliteration (per-layer, top-16) ==="
"$PYTHON" bake_abliteration.py \
  --model "$MODEL" \
  --directions "$OUTPUT_DIR/refusal_direction.npz,$OUTPUT_DIR/safety_direction.npz" \
  --output "$OUT_MODEL" \
  --per-layer

echo ""
echo "=== Done: offline model candidate built ==="
echo "Do not restart production; custom-engine integration requires a separate review."
