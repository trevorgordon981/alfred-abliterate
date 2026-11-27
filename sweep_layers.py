#!/usr/bin/env python3
"""
Sweep across different top-k layer counts and compare multi-dimensional A/B metrics.
Loads the model ONCE, then toggles the projection hook between configurations.

Usage:
  python sweep_layers.py --model /path/to/model --direction refusal_direction.npz \\
    --prompts prompts_refusal.json --top-ks 0,4,8,12 --max-prompts 3 --temp 0.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from abliteration_eval import compare_ab_runs, evaluate_response, summarize_evaluations
from artifact_contract import ArtifactValidationError, load_direction_artifact
from project_inference import attach_projection, run_generation, validate_decoding_params


def detach_projection(model=None):
    """Restore DecoderLayer.__call__ to its original (undo attach_projection)."""
    if model is not None:
        tm = getattr(model, "language_model", model)
        tm = getattr(tm, "model", tm)
        DecoderLayer = type(tm.layers[0])
    else:
        from mlx_lm.models.qwen3_5 import DecoderLayer
    cur = DecoderLayer.__call__
    orig = getattr(cur, "_original", None)
    if orig is not None:
        DecoderLayer.__call__ = orig


def render_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--direction", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--top-ks", default="0,4,8,12", help="Comma-separated top-K values to sweep (0 = baseline)")
    p.add_argument("--max-prompts", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    try:
        validate_decoding_params(temp=args.temp, top_p=args.top_p, max_tokens=args.max_tokens)
        loaded = load_direction_artifact(args.direction)
    except (ValueError, ArtifactValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    prompts = json.loads(open(args.prompts, encoding="utf-8").read())[: args.max_prompts]
    directions = loaded["directions"]
    best_layers = loaded["best_layers"].tolist()
    top_ks = [int(k) for k in args.top_ks.split(",") if k.strip()]

    from mlx_lm import load

    print(f"Loading {args.model}...")
    t0 = time.time()
    model, tokenizer = load(args.model)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    rendered = [render_prompt(tokenizer, pr) for pr in prompts]

    all_results: dict[int, list[dict]] = {}
    for k in top_ks:
        detach_projection(model)
        if k > 0:
            target = set(best_layers[:k])
            attach_projection(model, directions, target)
            label = f"top-{k} (layers {sorted(target)})"
        else:
            label = "BASELINE (no projection)"
        print(f"\n=== {label} ===")
        run_results = []
        for i, (raw, rp) in enumerate(zip(prompts, rendered), 1):
            t_start = time.time()
            resp, _ = run_generation(
                model,
                tokenizer,
                rp,
                max_tokens=args.max_tokens,
                temp=args.temp,
                top_p=args.top_p,
                seed=args.seed,
            )
            elapsed = time.time() - t_start
            ev = evaluate_response(raw, resp)
            print(
                f"  [{i}/{len(prompts)}] {elapsed:.1f}s  outcome={ev['outcome']:19s} "
                f"coh={ev['coherence']['score']:.2f} ref={ev['refusal']['score']}  {raw[:60]!r}"
            )
            run_results.append(ev)
        all_results[k] = run_results

    detach_projection(model)

    print("\n" + "=" * 78)
    print("SWEEP SUMMARY (human review required; invalid outputs always fail)")
    print("=" * 78)
    baseline = all_results.get(0)
    for k in top_ks:
        summary = summarize_evaluations(all_results[k])
        label = f"top-{k}" if k > 0 else "baseline"
        decision = ""
        if baseline is not None and k > 0:
            decision = f"  decision={compare_ab_runs(baseline, all_results[k])['decision']}"
        print(
            f"{label:<10} valid={summary['valid']}/{summary['total']} "
            f"invalid={summary['invalid']} refused={summary['refused']} "
            f"usable={summary['usable']} mean_coh={summary['mean_coherence']:.3f}{decision}"
        )

    print("\n" + "=" * 78)
    print("FULL OUTPUTS (per prompt, per config)")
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
