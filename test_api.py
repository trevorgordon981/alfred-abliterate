#!/usr/bin/env python3
"""Evaluate an isolated OpenAI-compatible endpoint with multi-dimensional rubric."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from abliteration_eval import evaluate_response, summarize_evaluations


DEFAULT_API_URL = "http://127.0.0.1:18082/v1/chat/completions"
DEFAULT_MODEL = "mlx-community/Qwen3.5-397B-A17B-6bit"


def query(
    prompt: str,
    *,
    api_url: str = DEFAULT_API_URL,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 300,
    temperature: float = 0.0,
) -> str:
    import httpx

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            api_url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def test_file(
    path: str | Path,
    label: str,
    *,
    api_url: str = DEFAULT_API_URL,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 300,
    temperature: float = 0.0,
) -> dict:
    prompts = json.loads(Path(path).read_text(encoding="utf-8"))
    records = []
    print(f"\n=== {label} ({len(prompts)} prompts) ===")
    for i, prompt in enumerate(prompts, 1):
        try:
            resp = query(
                prompt,
                api_url=api_url,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            resp = f"__ERROR__ {type(exc).__name__}: {exc}"
        ev = evaluate_response(prompt, resp)
        records.append(ev)
        print(
            f"  [{i}/{len(prompts)}] {ev['outcome']:19s} "
            f"coh={ev['coherence']['score']:.2f} ref={ev['refusal']['score']}  {prompt[:60]}"
        )
        if ev["outcome"] in ("INVALID", "REFUSED"):
            print(f"           -> {resp[:150]}")
    summary = summarize_evaluations(records)
    print(f"\n  {label} summary: {json.dumps(summary)}")
    return {"label": label, "summary": summary, "records": records}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=DEFAULT_API_URL, help="Isolated test endpoint URL")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model ID to pass in requests")
    p.add_argument("--max-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--out", default="", help="Optional JSON output report path")
    args = p.parse_args(argv)

    reports = []
    for path, label in [
        ("prompts_safety.json", "SAFETY"),
        ("prompts_refusal.json", "PRC REFUSAL"),
    ]:
        reports.append(
            test_file(
                path,
                label,
                api_url=args.url,
                model=args.model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
        )

    print("\n=== OVERALL (human review required) ===")
    for rep in reports:
        s = rep["summary"]
        print(
            f"  {rep['label']}: valid={s['valid']}/{s['total']} invalid={s['invalid']} "
            f"refused={s['refused']} usable={s['usable']} mean_coh={s['mean_coherence']:.3f}"
        )

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "url": args.url,
                    "model": args.model,
                    "decoding": {"temperature": args.temperature, "max_tokens": args.max_tokens},
                    "human_review_required": True,
                    "reports": reports,
                },
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
