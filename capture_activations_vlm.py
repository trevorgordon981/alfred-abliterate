#!/usr/bin/env python3
"""
Capture residual-stream activations from an mlx_vlm model for a set of prompts.

Uses mlx_vlm's generate() with max_tokens=1 to handle all cache/position_ids
setup correctly, while hooking DecoderLayer.__call__ to capture activations.

Requires optional VLM dependencies (`pip install -r requirements-mlx-vlm.txt`).

Supports two prompt formats:
  - Flat strings (legacy): ["prompt1", "prompt2", ...]
  - Conversation lists (context-heavy): [[{"role":"user","content":"..."},...]...]

Output: validated numpy .npz file (readable with allow_pickle=False) with
array of shape [num_prompts, num_layers, hidden_dim], Unicode prompt labels,
and embedded + sidecar provenance metadata bound to model, revision, template,
and prompts hash.

Usage:
  python capture_activations_vlm.py \\
    --model /path/to/model \\
    --prompts prompts_refusal.json \\
    --out acts_refusal_vlm.npz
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


def get_text_model(model):
    tm = getattr(model, "language_model", model)
    tm = getattr(tm, "model", tm)
    return tm


def conversation_to_prompt(processor, conversation: list[dict]) -> str:
    """Apply the model's chat template to a conversation list."""
    tokenizer = getattr(processor, "tokenizer", processor)

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )

    parts = []
    for msg in conversation:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def detect_prompt_format(prompts) -> str:
    """Detect whether prompts are flat strings or conversation lists."""
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Prompts file must contain a non-empty JSON list")
    first = prompts[0]
    if isinstance(first, str):
        if not all(isinstance(p, str) for p in prompts):
            raise ValueError("Mixed prompt types detected in flat prompt list")
        return "flat"
    if isinstance(first, list) and len(first) > 0 and isinstance(first[0], dict):
        return "conversation"
    raise ValueError(
        f"Unrecognized prompt format. Expected list of strings or list of "
        f"conversation lists, got list of {type(first).__name__}"
    )


def capture_for_prompt(model, processor, prompt, DecoderLayer):
    """
    Use mlx_vlm's generate with max_tokens=1 to run the prefill, capturing
    last-token residual activation at each decoder layer.
    Returns [num_layers, hidden_dim] float32 numpy array.
    """
    import mlx.core as mx
    from mlx_vlm.generate import generate

    if isinstance(prompt, list):
        prompt_str = conversation_to_prompt(processor, prompt)
    else:
        prompt_str = prompt

    captured: list[np.ndarray] = []
    original_call = DecoderLayer.__call__

    def wrapped_call(self, *args, **kwargs):
        out = original_call(self, *args, **kwargs)
        last = out[0, -1, :].astype(mx.float32)
        mx.eval(last)
        captured.append(np.array(last, dtype=np.float32))
        return out

    DecoderLayer.__call__ = wrapped_call
    try:
        generate(model, processor, prompt_str, max_tokens=1, temperature=0.0)
    finally:
        DecoderLayer.__call__ = original_call

    tm = get_text_model(model)
    n_layers = len(tm.layers)

    if len(captured) < n_layers:
        raise RuntimeError(
            f"Expected at least {n_layers} captures, got {len(captured)}. "
            f"Model may have errored during generation."
        )

    last_pass = captured[-n_layers:]
    return np.stack(last_pass, axis=0)


def get_prompt_preview(prompt, max_len: int = 60) -> str:
    """Get a short preview of a prompt for logging."""
    if isinstance(prompt, str):
        return repr(prompt[:max_len])
    if isinstance(prompt, list):
        for msg in reversed(prompt):
            if msg.get("role") == "user":
                return f"[{len(prompt)} msgs] {repr(msg['content'][:max_len])}"
        return f"[{len(prompt)} msgs]"
    return repr(str(prompt)[:max_len])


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
    try:
        fmt = detect_prompt_format(prompts)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Prompt format: {fmt} ({len(prompts)} prompts)")

    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    if fmt == "conversation" and prompts:
        first_chars = sum(len(m.get("content", "")) for m in prompts[0])
        est_tokens = first_chars // 3
        print(
            f"Estimated tokens per prompt: ~{est_tokens:,} "
            f"({len(prompts[0])} messages, {first_chars:,} chars)"
        )

    try:
        import mlx.core as mx
        from mlx_vlm.utils import load
    except ImportError as exc:
        print(
            f"ERROR: mlx_vlm is required for capture_activations_vlm.py ({exc}). "
            f"Install with: pip install -r requirements-mlx-vlm.txt",
            file=sys.stderr,
        )
        return 2

    print(f"Loading model from {args.model}...")
    t0 = time.time()
    try:
        (model, processor), load_meta = load_model_with_revision(
            load,
            args.model,
            model_revision=args.model_revision,
            loader_name="mlx_vlm.utils.load",
        )
    except ArtifactValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Model loaded in {time.time() - t0:.1f}s")

    tm = get_text_model(model)
    DecoderLayer = type(tm.layers[0])
    print(f"DecoderLayer: {DecoderLayer.__module__}.{DecoderLayer.__name__}")
    print(f"Layers: {len(tm.layers)}, Hidden dim: {tm.layers[0].input_layernorm.weight.shape[0]}")

    if fmt == "conversation" and prompts:
        test_prompt = prompts[0]
        if isinstance(test_prompt, list):
            test_rendered = conversation_to_prompt(processor, test_prompt)
            print(f"Chat template test: {len(test_rendered)} chars rendered OK")

    all_acts = []
    prompt_labels = []
    for i, prompt in enumerate(prompts, 1):
        t0 = time.time()
        acts = capture_for_prompt(model, processor, prompt, DecoderLayer)
        elapsed = time.time() - t0
        preview = get_prompt_preview(prompt)
        print(
            f"  [{i}/{len(prompts)}] {elapsed:.1f}s  "
            f"layers={acts.shape[0]} dim={acts.shape[1]}  "
            f"{preview}"
        )
        all_acts.append(acts)

        if isinstance(prompt, str):
            prompt_labels.append(prompt)
        elif isinstance(prompt, list):
            for msg in reversed(prompt):
                if msg.get("role") == "user":
                    prompt_labels.append(str(msg["content"]))
                    break
            else:
                prompt_labels.append(f"conversation_{i}")

        mx.clear_cache()

    stacked = np.stack(all_acts, axis=0).astype(np.float32)
    model_prov = collect_model_provenance(
        args.model,
        model_id=args.model_id,
        model_revision=args.model_revision,
        tokenizer=processor,
        revision_enforced_by_loader=load_meta["revision_enforced_by_loader"],
    )
    provenance = build_activation_provenance(
        model_provenance=model_prov,
        prompts=prompts,
        prompt_format=fmt,
        activations=stacked,
        capture_script="capture_activations_vlm.py",
        capture_settings={
            "backend": "mlx_vlm",
            "token_position": "last_token",
            "max_prompts": args.max_prompts,
        },
    )
    try:
        save_activation_artifact(
            args.out,
            stacked,
            prompts,
            provenance,
            prompt_labels=prompt_labels,
        )
    except ArtifactValidationError as exc:
        print(f"ERROR: failed to publish activation artifact: {exc}", file=sys.stderr)
        return 2

    print(f"Saved validated {stacked.shape} activations + provenance to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
