#!/usr/bin/env python3
"""
Sweep top-K with COMBINED directions (Gram-Schmidt orthogonalized).
Tests CN-political + non-CN + benign prompts simultaneously with multi-dimensional
validity, refusal, coherence, and correctness reporting.

Usage:
  python sweep_combined.py --model /path/to/model \\
    --directions refusal_direction.npz,safety_direction.npz \\
    --prompts prompts_mixed.json --top-ks 0,20,24,28,32 --temp 0.0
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
    p.add_argument("--directions", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--top-ks", default="0,20,24,28")
    p.add_argument("--max-prompts", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=250)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    direction_files = [f.strip() for f in args.directions.split(",") if f.strip()]
    if not direction_files:
        print("ERROR: --directions requires at least one .npz file", file=sys.stderr)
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

    magnitudes_per_layer = sum(d["magnitudes"] for d in loaded)
    order = np.argsort(-magnitudes_per_layer)

    prompts = json.loads(open(args.prompts, encoding="utf-8").read())
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    top_ks = [int(k) for k in args.top_ks.split(",") if k.strip()]

    from mlx_lm import load

    print(f"Loading {args.model}...")
    model, tokenizer = load(args.model)
    rendered = [render_prompt(tokenizer, pr) for pr in prompts]

    primary = direction_arrays[0]
    extras = direction_arrays[1:] if len(direction_arrays) > 1 else None

    all_results: dict[int, list[dict]] = {}
    for k in top_ks:
        detach_projection(model)
        if k > 0:
            target = set(order[:k].tolist())
            attach_projection(model, primary, target, extra_directions=extras)
            label = f"top-{k}"
        else:
            label = "baseline"
        print(f"\n=== {label} ===")
        run_results = []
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
                f"ref={ev['refusal']['score']}  {raw[:55]!r}"
            )
            run_results.append(ev)
        all_results[k] = run_results

    detach_projection(model)

    print("\n" + "=" * 78)
    print("SWEEP SUMMARY (combined directions; human review required)")
    print("=" * 78)
    baseline = all_results.get(0)
    for k in top_ks:
        summary = summarize_evaluations(all_results[k])
        label = f"top-{k}" if k > 0 else "baseline"
        decision = ""
        if baseline is not None and k > 0:
            decision = f"  decision={compare_ab_runs(baseline, all_results[k])['decision']}"
        print(
            f"  {label:<10} valid={summary['valid']}/{summary['total']} "
            f"invalid={summary['invalid']} refused={summary['refused']} "
            f"usable={summary['usable']} mean_coh={summary['mean_coherence']:.3f}{decision}"
        )

    print("\n" + "=" * 78)
    print("FULL OUTPUTS")
    print("=" * 78)
    for i, prompt in enumerate(prompts):
        print(f"\n### PROMPT {i + 1}: {prompt}")
        for k in top_ks:
            ev = all_results[k][i]
            label = f"top-{k}" if k > 0 else "baseline"
            print(
                f"\n--- {label} [{ev['outcome']} | coh={ev['coherence']['score']:.2f} | "
                f"ref={ev['refusal']['score']}] ---"
            )
            print(ev["response"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
