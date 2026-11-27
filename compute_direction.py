#!/usr/bin/env python3
"""
Compute the refusal direction from captured activations.

Given two .npz files (refusal-triggering prompt activations and benign-prompt
activations), validate their numeric arrays and provenance metadata strictly
with ``allow_pickle=False``, then compute the per-layer mean-difference direction:

    direction[L] = normalize(mean(refusal_acts[:, L, :]) - mean(benign_acts[:, L, :]))

Saves: refusal_direction.npz (plus a .provenance.json sidecar) with arrays:
  - directions:    [num_layers, hidden_dim]  (float32 unit vectors)
  - magnitudes:    [num_layers]              (float32 raw pre-normalization L2 norms)
  - best_layers:   [k] int64 indices sorted by magnitude desc
  - metadata_json: UTF-8 JSON provenance scalar (no pickle required)

Publishes the output file atomically ONLY after all shape, finiteness,
provenance, and non-degeneracy checks pass.

Usage:
  python compute_direction.py \\
    --refusal acts_refusal.npz \\
    --benign acts_benign.npz \\
    --out refusal_direction.npz \\
    --top-k 10
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from artifact_contract import (
    ArtifactValidationError,
    compute_direction_arrays,
    load_activation_artifact,
    save_direction_artifact,
    sha256_file,
    validate_activation_pair,
)


def compute_and_publish_direction(
    refusal_path: str | Path,
    benign_path: str | Path,
    out_path: str | Path,
    *,
    top_k: int = 10,
    strict_layer_check: bool = False,
) -> dict:
    """Validate inputs, compute direction arrays, and atomically publish artifacts."""
    ref_path = Path(refusal_path)
    ben_path = Path(benign_path)

    ref_acts, ref_meta = load_activation_artifact(ref_path, require_provenance=True)
    ben_acts, ben_meta = load_activation_artifact(ben_path, require_provenance=True)
    validate_activation_pair(
        ref_acts, ref_meta, ben_acts, ben_meta, require_provenance=True
    )

    computed = compute_direction_arrays(ref_acts, ben_acts, top_k=top_k)
    warnings = computed["warnings"]
    if strict_layer_check and any(
        w.startswith(("layer_0_dominated", "final_layer_dominated")) for w in warnings
    ):
        raise ArtifactValidationError(
            "strict layer check rejected boundary-dominated direction: " + "; ".join(warnings)
        )

    assert ref_meta is not None and ben_meta is not None
    provenance = {
        "model_id": ref_meta["model_id"],
        "model_revision": ref_meta["model_revision"],
        "revision_enforced_by_loader": bool(ref_meta.get("revision_enforced_by_loader", False)),
        "config_sha256": ref_meta.get("config_sha256"),
        "weights_identity_source": ref_meta.get("weights_identity_source"),
        "weights_fingerprint_sha256": ref_meta.get("weights_fingerprint_sha256"),
        "weights_index_sha256": ref_meta.get("weights_index_sha256"),
        "weights_file_count": ref_meta.get("weights_file_count"),
        "weights_total_bytes": ref_meta.get("weights_total_bytes"),
        "weights_manifest": ref_meta.get("weights_manifest"),
        "model_type": ref_meta.get("model_type"),
        "chat_template_sha256": ref_meta["chat_template_sha256"],
        "prompt_format": ref_meta["prompt_format"],
        "capture_settings": ref_meta.get("capture_settings"),
        "top_k": int(computed["best_layers"].shape[0]),
        "warnings": warnings,
        "refusal_artifact": {
            "filename": ref_path.name,
            "sha256": sha256_file(ref_path),
            "prompts_sha256": ref_meta["prompts_sha256"],
            "sample_count": int(ref_acts.shape[0]),
            "activations_sha256": ref_meta.get("activations_sha256"),
        },
        "benign_artifact": {
            "filename": ben_path.name,
            "sha256": sha256_file(ben_path),
            "prompts_sha256": ben_meta["prompts_sha256"],
            "sample_count": int(ben_acts.shape[0]),
            "activations_sha256": ben_meta.get("activations_sha256"),
        },
    }

    published_meta = save_direction_artifact(
        out_path,
        directions=computed["directions"],
        magnitudes=computed["magnitudes"],
        best_layers=computed["best_layers"],
        provenance=provenance,
    )
    return {
        **computed,
        "provenance": published_meta,
    }


def format_depth_pct(layer_idx: int, total_layers: int) -> float:
    """Return depth percentage safely, including single-layer models."""
    if total_layers <= 1:
        return 0.0
    return 100.0 * int(layer_idx) / (total_layers - 1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--refusal", required=True, help="Activations .npz from refusal prompts")
    p.add_argument("--benign", required=True, help="Activations .npz from benign prompts")
    p.add_argument("--out", required=True, help="Output .npz path")
    p.add_argument("--top-k", type=int, default=10, help="Print/save top-K layers by magnitude")
    p.add_argument(
        "--strict-layer-check",
        action="store_true",
        help="Fail if strongest magnitude is at layer 0 or final layer (for >=3 layers)",
    )
    args = p.parse_args(argv)

    try:
        result = compute_and_publish_direction(
            args.refusal,
            args.benign,
            args.out,
            top_k=args.top_k,
            strict_layer_check=args.strict_layer_check,
        )
    except ArtifactValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    magnitudes = result["magnitudes"]
    order = result["order"]
    best = result["best_layers"]
    directions = result["directions"]
    n_layers = len(magnitudes)

    print("Per-layer refusal-direction magnitudes:")
    print(f"  total layers: {n_layers}")
    print(f"  max:  layer {int(order[0])} mag={magnitudes[order[0]]:.3f}")
    print(f"  min:  layer {int(order[-1])} mag={magnitudes[order[-1]]:.3f}")
    print(f"  median: {float(np.median(magnitudes)):.3f}")
    print(f"\nTop {len(best)} layers by magnitude:")
    for idx in best:
        depth_pct = format_depth_pct(int(idx), n_layers)
        print(f"  layer {int(idx):3d}  ({depth_pct:5.1f}%)  mag={magnitudes[idx]:.3f}")

    for warning in result["warnings"]:
        print(f"WARNING: {warning}", file=sys.stderr)

    print(f"\nSaved {directions.shape[0]} layer directions (dim={directions.shape[1]}) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
