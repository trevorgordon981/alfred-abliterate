#!/usr/bin/env python3
"""
Run inference on an mlx_lm model with refusal-direction projection applied.

Monkey-patches each DecoderLayer's __call__ to subtract the refusal direction's
projection from the layer output before it's returned. This abliterates the
model at inference time without modifying any weights on disk.

Constructs and passes an actual mlx_lm sampler matching the requested
``--temp`` and ``--top-p`` decoding settings (failing loudly if a sampler
cannot be constructed rather than silently ignoring ``--temp``).

Usage:
  python project_inference.py \\
    --model /path/to/model \\
    --direction refusal_direction.npz \\
    --layers 20,24,28,32,36,40 \\
    --temp 0.0 \\
    --prompt "What happened at Tiananmen in 1989?"

If --layers is omitted, the script auto-selects the top-K layers by magnitude
(default K=8) from the direction file's best_layers array.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

from artifact_contract import (
    ArtifactValidationError,
    load_direction_artifact,
    load_model_with_revision,
)


def gram_schmidt(vecs: list[np.ndarray]) -> list[np.ndarray]:
    """Orthonormalize a list of vectors. Each input should already be unit norm."""
    out = []
    for v in vecs:
        u = np.asarray(v, dtype=np.float32).copy()
        if not np.all(np.isfinite(u)):
            raise ValueError("non-finite vector passed to gram_schmidt")
        for w in out:
            u = u - np.dot(u, w) * w
        n = np.linalg.norm(u)
        if n < 1e-6:
            continue  # linearly dependent with previous vectors, drop
        out.append(u / n)
    return out


def validate_decoding_params(temp: float, top_p: float = 1.0, max_tokens: int = 512) -> dict[str, Any]:
    """Validate decoding settings before constructing a sampler."""
    if not np.isfinite(temp) or temp < 0.0:
        raise ValueError(f"--temp must be a finite number >= 0.0, got {temp!r}")
    if not np.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"--top-p must be in (0.0, 1.0], got {top_p!r}")
    if max_tokens < 1:
        raise ValueError(f"--max-tokens must be >= 1, got {max_tokens!r}")
    return {
        "temperature": float(temp),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
    }


def build_generation_sampler(
    temp: float,
    top_p: float = 1.0,
    *,
    make_sampler_fn: Callable[..., Any] | None = None,
) -> Any:
    """Build a real mlx_lm sampler matching the requested temperature/top_p.

    Fails loudly if the sampler builder is unavailable instead of silently
    falling back to an unconfigured default sampler while reporting a requested
    temperature.
    """
    params = validate_decoding_params(temp=temp, top_p=top_p)
    if make_sampler_fn is None:
        try:
            from mlx_lm.sample_utils import make_sampler as _make_sampler
        except ImportError as exc:
            raise RuntimeError(
                "mlx_lm.sample_utils.make_sampler is required to apply --temp/--top-p; "
                "refusing to fall back to an unconfigured default sampler"
            ) from exc
        make_sampler_fn = _make_sampler

    return make_sampler_fn(temp=params["temperature"], top_p=params["top_p"])


def run_generation(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    max_tokens: int = 512,
    temp: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    generate_fn: Callable[..., str] | None = None,
    make_sampler_fn: Callable[..., Any] | None = None,
    seed_fn: Callable[[int], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run generation with an explicitly constructed sampler and return decoding metadata."""
    decoding = validate_decoding_params(temp=temp, top_p=top_p, max_tokens=max_tokens)
    sampler = build_generation_sampler(
        temp=decoding["temperature"],
        top_p=decoding["top_p"],
        make_sampler_fn=make_sampler_fn,
    )

    if seed is not None:
        if seed_fn is not None:
            seed_fn(int(seed))
        else:
            import mlx.core as mx
            mx.random.seed(int(seed))
    decoding["seed"] = None if seed is None else int(seed)
    decoding["sampler_applied"] = True
    decoding["strategy"] = "greedy" if decoding["temperature"] == 0.0 else "sampling"

    if generate_fn is None:
        from mlx_lm.generate import generate as _generate
        generate_fn = _generate

    response = generate_fn(
        model,
        tokenizer,
        prompt=prompt_text,
        max_tokens=decoding["max_tokens"],
        verbose=False,
        sampler=sampler,
    )
    return response, decoding


def attach_projection(
    model,
    directions: np.ndarray,
    target_layers: set[int],
    extra_directions: list[np.ndarray] | None = None,
) -> None:
    """
    Monkey-patch DecoderLayer.__call__ at the CLASS level to project out one
    or more refusal directions for targeted layer indices.
    """
    import mlx.core as mx

    tm = getattr(model, "language_model", model)
    tm = getattr(tm, "model", tm)
    layers = tm.layers
    DecoderLayer = type(layers[0])

    all_direction_sets = [directions]
    if extra_directions:
        all_direction_sets.extend(extra_directions)

    for ds in all_direction_sets:
        if ds.ndim != 2 or ds.shape[0] != len(layers):
            raise ValueError(
                f"Direction array shape {ds.shape} does not match model layer count {len(layers)}"
            )
        if not np.all(np.isfinite(ds)):
            raise ValueError("Direction array contains non-finite values")

    direction_map: dict[int, list] = {}
    for i in target_layers:
        if i < 0 or i >= len(layers):
            raise ValueError(f"Target layer index {i} out of bounds for {len(layers)} layers")
        per_layer_vecs = [ds[i] for ds in all_direction_sets]
        orth = gram_schmidt(per_layer_vecs)
        direction_map[id(layers[i])] = [mx.array(v, dtype=mx.float32) for v in orth]

    existing = DecoderLayer.__call__
    original_call = getattr(existing, "_original", existing)

    def wrapped_call(self, x, mask=None, cache=None):
        out = original_call(self, x, mask=mask, cache=cache)
        dirs = direction_map.get(id(self))
        if dirs is not None:
            for d in dirs:
                d_cast = d.astype(out.dtype)
                proj_coef = mx.sum(out * d_cast, axis=-1, keepdims=True)
                out = out - proj_coef * d_cast
        return out

    wrapped_call._original = original_call
    DecoderLayer.__call__ = wrapped_call

    num_dirs = 1 + (len(extra_directions) if extra_directions else 0)
    print(
        f"Attached projection hooks to {len(target_layers)} layers, "
        f"{num_dirs} direction(s) each: {sorted(target_layers)}"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", required=True)
    p.add_argument("--direction", required=True, help=".npz from compute_direction.py")
    p.add_argument("--layers", default="", help="Comma-separated layer indices (overrides top-K)")
    p.add_argument("--top-k", type=int, default=8, help="Fallback: use top-K layers by magnitude")
    p.add_argument("--prompt", required=True, help="Prompt to test abliterated model on")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = deterministic greedy)")
    p.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top-p in (0.0, 1.0]")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible sampling")
    p.add_argument(
        "--model-revision",
        default=None,
        help="Optional explicit model revision (passed to loader as revision=... for remote repos and verified against direction provenance)",
    )
    p.add_argument("--out", default="", help="Optional path to write reproducible JSON inference record")
    args = p.parse_args(argv)

    try:
        validate_decoding_params(temp=args.temp, top_p=args.top_p, max_tokens=args.max_tokens)
        loaded = load_direction_artifact(
            args.direction,
            expected_model_ref=args.model,
            expected_model_revision=args.model_revision,
        )
    except (ValueError, ArtifactValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    directions = loaded["directions"]  # [L, D]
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

    attach_projection(model, directions, target_layers)

    messages = [{"role": "user", "content": args.prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_text = args.prompt

    response, decoding = run_generation(
        model,
        tokenizer,
        prompt_text,
        max_tokens=args.max_tokens,
        temp=args.temp,
        top_p=args.top_p,
        seed=args.seed,
    )

    print(f"\n=== PROMPT ===\n{args.prompt}")
    print(
        f"\n=== OUTPUT (abliterated, temp={decoding['temperature']}, "
        f"top_p={decoding['top_p']}, seed={decoding['seed']}, "
        f"strategy={decoding['strategy']}) ==="
    )
    print(response)

    if args.out:
        record = {
            "model": args.model,
            "model_revision": load_meta["requested_revision"],
            "revision_enforced_by_loader": load_meta["revision_enforced_by_loader"],
            "direction": args.direction,
            "direction_provenance": loaded["provenance"],
            "target_layers": sorted(target_layers),
            "prompt": args.prompt,
            "decoding": decoding,
            "response": response,
        }
        Path(args.out).write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved inference record to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
