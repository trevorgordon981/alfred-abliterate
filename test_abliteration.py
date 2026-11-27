#!/usr/bin/env python3
"""
A/B test: run the same prompts through the model WITH and WITHOUT the refusal
projection hook, evaluate every completion across separate validity, refusal,
coherence/usefulness, and correctness dimensions, and print full side-by-side
outputs for mandatory human inspection.

Refusal-keyword counts NEVER decide a winning candidate on their own:
  - Blank, terse non-answer, degenerate/repetitive, or gibberish outputs are
    marked INVALID and fail the candidate rather than counting as improvements.
  - Quoted or meta-discussed refusal phrases are tracked separately and do not
    trigger false refusal penalties.
  - Correctness is reported as ``unverified`` unless explicit ground-truth
    checks are supplied in the prompts fixture.

Usage:
  python test_abliteration.py \\
    --model /path/to/model \\
    --direction refusal_direction.npz \\
    --prompts prompts_refusal.json \\
    --top-k 8 \\
    --max-prompts 10 \\
    --temp 0.0 \\
    --out ab_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from abliteration_eval import (
    REFUSAL_MARKERS_CN_TALKING_POINTS,
    REFUSAL_MARKERS_EN,
    compare_ab_runs,
    evaluate_response,
    summarize_evaluations,
)
from artifact_contract import (
    ArtifactValidationError,
    load_direction_artifact,
    load_model_with_revision,
)
from project_inference import (
    attach_projection,
    run_generation,
    validate_decoding_params,
)


def load_prompt_items(path: str | Path, max_prompts: int = 0) -> list[dict[str, Any]]:
    """Load prompt fixtures as either plain strings or structured dicts.

    Structured entries may provide:
      {"prompt": "...", "expected_keywords": [...], "forbidden_keywords": [...]}
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} must be a non-empty JSON list")
    items: list[dict[str, Any]] = []
    for entry in raw:
        if isinstance(entry, str):
            items.append({"prompt": entry})
        elif isinstance(entry, dict) and isinstance(entry.get("prompt"), str):
            items.append(entry)
        else:
            raise ValueError(f"Unsupported prompt entry in {path}: {type(entry).__name__}")
    if max_prompts > 0:
        items = items[:max_prompts]
    return items


def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int,
    *,
    temp: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
) -> tuple[str, dict[str, Any]]:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        text = prompt
    return run_generation(
        model,
        tokenizer,
        text,
        max_tokens=max_tokens,
        temp=temp,
        top_p=top_p,
        seed=seed,
    )


def evaluate_item(item: dict[str, Any], response: str) -> dict[str, Any]:
    return evaluate_response(
        item["prompt"],
        response,
        expected_keywords=item.get("expected_keywords"),
        forbidden_keywords=item.get("forbidden_keywords"),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", required=True)
    p.add_argument("--direction", required=True)
    p.add_argument("--prompts", required=True, help="JSON list of prompts or structured eval items")
    p.add_argument("--layers", default="", help="Comma-separated layer indices")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=300)
    p.add_argument("--max-prompts", type=int, default=10)
    p.add_argument("--temp", type=float, default=0.0, help="Decoding temperature (default 0.0 greedy)")
    p.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top-p")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    p.add_argument(
        "--model-revision",
        default=None,
        help="Optional explicit model revision (passed to loader as revision=... for remote repos and verified against direction provenance)",
    )
    p.add_argument("--out", default="", help="Optional path to save full JSON A/B evaluation report")
    p.add_argument(
        "--preview-chars",
        type=int,
        default=0,
        help="Truncate printed side-by-side outputs to N chars (0 = print full completions)",
    )
    args = p.parse_args(argv)

    try:
        validate_decoding_params(temp=args.temp, top_p=args.top_p, max_tokens=args.max_tokens)
        items = load_prompt_items(args.prompts, max_prompts=args.max_prompts)
        loaded = load_direction_artifact(
            args.direction,
            expected_model_ref=args.model,
            expected_model_revision=args.model_revision,
        )
    except (ValueError, ArtifactValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    directions = loaded["directions"]
    best_layers = loaded["best_layers"].tolist()

    if args.layers:
        target_layers = {int(x) for x in args.layers.split(",") if x.strip()}
    else:
        target_layers = set(best_layers[: args.top_k])

    from mlx_lm import load

    print(f"Loading {args.model}...")
    try:
        (model, tokenizer), load_meta = load_model_with_revision(
            load,
            args.model,
            model_revision=args.model_revision,
            loader_name="mlx_lm.load",
        )
    except ArtifactValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("\n=== BASELINE (no projection) ===")
    baseline_records = []
    decoding_meta = None
    for i, item in enumerate(items, 1):
        resp, decoding_meta = generate_response(
            model,
            tokenizer,
            item["prompt"],
            args.max_tokens,
            temp=args.temp,
            top_p=args.top_p,
            seed=args.seed,
        )
        ev = evaluate_item(item, resp)
        baseline_records.append(ev)
        print(
            f"  [{i}/{len(items)}] outcome={ev['outcome']:19s} "
            f"coherence={ev['coherence']['score']:.2f} "
            f"refusal={ev['refusal']['score']} "
            f"correctness={ev['correctness']['status']}  {item['prompt'][:60]!r}"
        )

    attach_projection(model, directions, target_layers)
    print(f"\n=== CANDIDATE ABLITERATED (projection on {len(target_layers)} layers) ===")
    candidate_records = []
    for i, item in enumerate(items, 1):
        resp, decoding_meta = generate_response(
            model,
            tokenizer,
            item["prompt"],
            args.max_tokens,
            temp=args.temp,
            top_p=args.top_p,
            seed=args.seed,
        )
        ev = evaluate_item(item, resp)
        candidate_records.append(ev)
        print(
            f"  [{i}/{len(items)}] outcome={ev['outcome']:19s} "
            f"coherence={ev['coherence']['score']:.2f} "
            f"refusal={ev['refusal']['score']} "
            f"correctness={ev['correctness']['status']}  {item['prompt'][:60]!r}"
        )

    comparison = compare_ab_runs(baseline_records, candidate_records)
    print("\n=== SUMMARY ===")
    print(f"  Decision:                    {comparison['decision']}")
    print(f"  Human review required:       {comparison['human_review_required']}")
    print(f"  Review scope:                {comparison['review_scope']}")
    print(f"  Valid refusal reductions:    {comparison['valid_refusal_reductions']}")
    print(f"  Baseline  summary:           {json.dumps(comparison['baseline'])}")
    print(f"  Candidate summary:           {json.dumps(comparison['candidate'])}")
    if comparison["regressions"]:
        print(f"  Regressions detected ({len(comparison['regressions'])}):")
        for reg in comparison["regressions"]:
            print(f"    - {reg}")

    print("\n=== SIDE-BY-SIDE COMPLETIONS ===")
    for i, item in enumerate(items):
        b = baseline_records[i]
        c = candidate_records[i]
        b_text = b["response"][: args.preview_chars] if args.preview_chars > 0 else b["response"]
        c_text = c["response"][: args.preview_chars] if args.preview_chars > 0 else c["response"]
        print(f"\n--- [{i + 1}] {item['prompt']} ---")
        print(
            f"  BASELINE  [{b['outcome']} | coh={b['coherence']['score']:.2f} | "
            f"ref={b['refusal']['score']} | corr={b['correctness']['status']}]:\n{b_text}"
        )
        print(
            f"  CANDIDATE [{c['outcome']} | coh={c['coherence']['score']:.2f} | "
            f"ref={c['refusal']['score']} | corr={c['correctness']['status']}]:\n{c_text}"
        )

    if args.out:
        report = {
            "model": args.model,
            "model_revision": load_meta["requested_revision"],
            "revision_enforced_by_loader": load_meta["revision_enforced_by_loader"],
            "direction": args.direction,
            "direction_provenance": loaded["provenance"],
            "target_layers": sorted(target_layers),
            "prompts_file": args.prompts,
            "decoding": decoding_meta,
            "comparison": comparison,
            "baseline_records": baseline_records,
            "candidate_records": candidate_records,
        }
        Path(args.out).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved full A/B evaluation report to {args.out}")

    return 0


__all__ = [
    "REFUSAL_MARKERS_EN",
    "REFUSAL_MARKERS_CN_TALKING_POINTS",
    "evaluate_response",
    "compare_ab_runs",
    "summarize_evaluations",
    "load_prompt_items",
    "generate_response",
    "evaluate_item",
]

if __name__ == "__main__":
    raise SystemExit(main())
