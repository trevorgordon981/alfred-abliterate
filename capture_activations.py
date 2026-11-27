#!/usr/bin/env python3
"""
Capture residual-stream activations from an mlx_lm model for a set of prompts.

For each prompt, monkey-patches each DecoderLayer's __call__ to record the
layer's output (the residual stream after the full attn+MLP block), runs the
model's native forward pass (which handles masks correctly), and records the
LAST-TOKEN activation at each layer.

Output: validated numpy .npz file (readable with allow_pickle=False) with
array of shape [num_prompts, num_layers, hidden_dim], Unicode prompt labels,
and embedded + sidecar provenance metadata bound to model, revision, template,
and prompts hash.

Usage:
  python capture_activations.py \\
    --model /path/to/model \\
    --prompts prompts_refusal.json \\
    --out acts_refusal.npz

Designed for the qwen3_5 model family (hybrid GatedDeltaNet + Attention + MoE).
Works on 4-bit quantized MLX weights. Run only in an approved maintenance
window after any live serving engine and inference jobs have stopped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from artifact_contract import (
    ArtifactValidationError,
    build_activation_provenance,
    collect_model_provenance,
    load_model_with_revision,
    save_activation_artifact,
)


def apply_chat_template(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    return prompt


def get_text_model(model):
    """Walk through wrappers to find the text model with .layers."""
    tm = getattr(model, "language_model", model)
    tm = getattr(tm, "model", tm)
    return tm


def capture_for_prompt(model, tokenizer, prompt: str, DecoderLayer):
    """
    Run one forward pass through the model's own __call__, capturing last-token
    residual activation at each decoder layer via a class-level monkey-patch
    on DecoderLayer.__call__ (instance-level doesn't work because Python looks
    up __call__ on the type, not the instance).
    Returns [num_layers, hidden_dim] float32 numpy array.
    """
    import mlx.core as mx

    tm = get_text_model(model)
    layers = tm.layers

    captured: list[np.ndarray] = []
    original_call = DecoderLayer.__call__

    def wrapped_call(self, x, mask=None, cache=None):
        out = original_call(self, x, mask=mask, cache=cache)
        last = out[0, -1, :].astype(mx.float32)
        mx.eval(last)
        captured.append(np.array(last, dtype=np.float32))
        return out

    DecoderLayer.__call__ = wrapped_call
    try:
        text = apply_chat_template(tokenizer, prompt)
        tokens = mx.array([tokenizer.encode(text)])
        try:
            cache = model.language_model.make_cache()
        except AttributeError:
            from mlx_lm.models.cache import make_prompt_cache
            cache = make_prompt_cache(model)
        _ = model(tokens, cache=cache)
    finally:
        DecoderLayer.__call__ = original_call

    if len(captured) != len(layers):
        raise RuntimeError(
            f"Expected {len(layers)} layer captures, got {len(captured)}"
        )
    return np.stack(captured, axis=0)  # [num_layers, hidden_dim]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-prompts", type=int, default=0)
    p.add_argument("--model-id", default=None, help="Optional canonical model identifier for provenance")
    p.add_argument(
        "--model-revision",
        default=None,
        help="Optional explicit model revision/commit (passed to loader as revision=... for remote repos and recorded in provenance)",
    )
    args = p.parse_args(argv)

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts or not all(isinstance(x, str) for x in prompts):
        print("ERROR: --prompts must be a non-empty JSON list of strings", file=sys.stderr)
        return 2
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    from mlx_lm import load

    print(f"Loading model from {args.model}...")
    t0 = time.time()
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
    print(f"Model loaded in {time.time() - t0:.1f}s")

    tm = get_text_model(model)
    DecoderLayer = type(tm.layers[0])

    all_acts = []
    for i, prompt in enumerate(prompts, 1):
        t0 = time.time()
        acts = capture_for_prompt(model, tokenizer, prompt, DecoderLayer)
        print(
            f"  [{i}/{len(prompts)}] {time.time() - t0:.1f}s  "
            f"layers={acts.shape[0]} dim={acts.shape[1]}  "
            f"{prompt[:60]!r}"
        )
        all_acts.append(acts)

    stacked = np.stack(all_acts, axis=0).astype(np.float32)
    model_prov = collect_model_provenance(
        args.model,
        model_id=args.model_id,
        model_revision=args.model_revision,
        tokenizer=tokenizer,
        revision_enforced_by_loader=load_meta["revision_enforced_by_loader"],
    )
    provenance = build_activation_provenance(
        model_provenance=model_prov,
        prompts=prompts,
        prompt_format="flat",
        activations=stacked,
        capture_script="capture_activations.py",
        capture_settings={
            "backend": "mlx_lm",
            "token_position": "last_token",
            "max_prompts": args.max_prompts,
        },
    )
    try:
        save_activation_artifact(args.out, stacked, prompts, provenance)
    except ArtifactValidationError as exc:
        print(f"ERROR: failed to publish activation artifact: {exc}", file=sys.stderr)
        return 2

    print(f"Saved validated {stacked.shape} activations + provenance to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
