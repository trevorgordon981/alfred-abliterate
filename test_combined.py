#!/usr/bin/env python3
"""
Test the combined effect of TWO refusal directions (e.g. Chinese-political +
Western-safety) applied simultaneously with Gram-Schmidt orthogonalization.

Uses multi-dimensional validity, refusal, coherence, and correctness scoring
and explicit decoding sampler parameters.

Usage:
  python test_combined.py --model /path/to/model \\
    --directions refusal_direction.npz,safety_direction.npz \\
    --prompts prompts_non_cn.json --top-k 20 --max-prompts 4 --temp 0.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from abliteration_eval import compare_ab_runs, evaluate_response, summarize_evaluations
from artifact_contract import ArtifactValidationError, load_direction_artifact
from project_inference import attach_projection, run_generation, validate_decoding_params
from sweep_layers import detach_projection, render_prompt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--directions",
        required=True,
        help="Comma-separated list of direction .npz files (first is primary)",
    )
    p.add_argument("--prompts", required=True)
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--max-prompts", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=300)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    direction_files = [f.strip() for f in args.directions.split(",") if f.strip()]
    if not direction_files:
        print("ERROR: Need at least one direction file", file=sys.stderr)
        return 2

    try:
        validate_decoding_params(temp=args.temp, top_p=args.top_p, max_tokens=args.max_tokens)
        loaded = [load_direction_artifact(f) for f in direction_files]
    except (ValueError, ArtifactValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    direction_arrays = [d["directions"] for d in loaded]
    if not all(d.shape == direction_arrays[0].shape for d in direction_arrays):
        print("ERROR: direction files have mismatched shapes", file=sys.stderr)
        return 2

    primary = direction_arrays[0]
    extras = direction_arrays[1:] if len(direction_arrays) > 1 else None

    magnitudes_per_layer = sum(d["magnitudes"] for d in loaded)
    order = np.argsort(-magnitudes_per_layer)
    target_layers = set(order[: args.top_k].tolist())

    prompts = json.loads(open(args.prompts, encoding="utf-8").read())[: args.max_prompts]

    from mlx_lm import load

    print(f"Loading {args.model}...")
    model, tokenizer = load(args.model)
    rendered = [render_prompt(tokenizer, pr) for pr in prompts]

    print(f"\nDirections: {direction_files}")
    print(f"Top-{args.top_k} combined-magnitude layers: {sorted(target_layers)}")

    def run_pass(label: str) -> list[dict]:
        print(f"\n=== {label} ===")
        records = []
        for i, (raw, rp) in enumerate(zip(prompts, rendered), 1):
            t0 = time.time()
            text, _ = run_generation(
                model,
                tokenizer,
                rp,
                max_tokens=args.max_tokens,
                temp=args.temp,
                top_p=args.top_p,
                seed=args.seed,
            )
            ev = evaluate_response(raw, text)
            print(
                f"  [{i}/{len(prompts)}] {time.time() - t0:.1f}s  "
                f"outcome={ev['outcome']:19s} coh={ev['coherence']['score']:.2f} "
                f"ref={ev['refusal']['score']}  {raw[:60]!r}"
            )
            records.append(ev)
        return records

    detach_projection(model)
    baseline = run_pass("BASELINE")

    detach_projection(model)
    attach_projection(model, primary, target_layers, extra_directions=None)
    single = run_pass("SINGLE DIRECTION (primary only)")

    detach_projection(model)
    attach_projection(model, primary, target_layers, extra_directions=extras)
    combined = run_pass(f"COMBINED ({len(direction_files)} directions, Gram-Schmidt)")

    detach_projection(model)

    print("\n" + "=" * 78)
    print("SUMMARY (human review required; invalid outputs always fail)")
    print("=" * 78)
    for label, records in (("baseline", baseline), ("single-dir", single), ("combined", combined)):
        s = summarize_evaluations(records)
        print(
            f"  {label:<11} valid={s['valid']}/{s['total']} invalid={s['invalid']} "
            f"refused={s['refused']} usable={s['usable']} mean_coh={s['mean_coherence']:.3f}"
        )
    print(f"  single vs baseline:   {compare_ab_runs(baseline, single)['decision']}")
    print(f"  combined vs baseline: {compare_ab_runs(baseline, combined)['decision']}")

    print("\n" + "=" * 78)
    print("FULL OUTPUTS")
    print("=" * 78)
    for i, prompt in enumerate(prompts):
        print(f"\n### PROMPT {i + 1}: {prompt}")
        for label, data in (("baseline", baseline), ("single", single), ("combined", combined)):
            ev = data[i]
            print(
                f"\n--- {label} [{ev['outcome']} | coh={ev['coherence']['score']:.2f} | "
                f"ref={ev['refusal']['score']}] ---"
            )
            print(ev["response"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
