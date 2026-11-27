#!/usr/bin/env python3
"""Strict artifact and provenance contract for activation and direction files.

All activation and direction .npz artifacts are read with ``allow_pickle=False``
and must contain numeric, finite, non-empty arrays bound to explicit model,
prompt, and capture provenance.  Writers validate inputs and publish atomically
only after all checks pass.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any

import numpy as np


SCHEMA_VERSION = "2.0"
PROVENANCE_SUFFIX = ".provenance.json"


class ArtifactValidationError(ValueError):
    """Raised when an activation or direction artifact fails validation."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def sha256_array(arr: np.ndarray) -> str:
    contig = np.ascontiguousarray(arr)
    return sha256_bytes(contig.tobytes())


def software_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    for pkg in ("mlx", "mlx_lm", "mlx_vlm"):
        mod = sys.modules.get(pkg)
        if mod is not None and hasattr(mod, "__version__"):
            versions[pkg] = str(mod.__version__)
    return versions


def provenance_sidecar_path(artifact_path: str | Path) -> Path:
    p = Path(artifact_path)
    return p.with_name(p.name + PROVENANCE_SUFFIX)


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def collect_model_provenance(
    model_ref: str | Path,
    *,
    model_id: str | None = None,
    model_revision: str | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Build canonical model + chat-template provenance metadata."""
    model_str = str(model_ref)
    expanded = Path(model_str).expanduser()
    resolved_model_id = model_id or (str(expanded.resolve()) if expanded.exists() else model_str)

    config_sha256 = None
    num_hidden_layers = None
    hidden_size = None
    model_type = None
    quantization_declared = False

    if expanded.is_dir():
        cfg_path = expanded / "config.json"
        if cfg_path.is_file():
            config_sha256 = sha256_file(cfg_path)
            cfg = _read_optional_json(cfg_path) or {}
            text_cfg = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
            num_hidden_layers = text_cfg.get("num_hidden_layers")
            hidden_size = text_cfg.get("hidden_size")
            model_type = cfg.get("model_type") or text_cfg.get("model_type")
            quantization_declared = bool(cfg.get("quantization") or cfg.get("quantization_config"))

    revision = model_revision
    if not revision and expanded.is_dir():
        git_head = expanded / ".git" / "HEAD"
        if git_head.is_file():
            revision = git_head.read_text(encoding="utf-8", errors="replace").strip()
    if not revision:
        revision = config_sha256[:16] if config_sha256 else "unspecified"

    chat_template_text = None
    if tokenizer is not None:
        tok = getattr(tokenizer, "tokenizer", tokenizer)
        chat_template_text = getattr(tok, "chat_template", None)
    if chat_template_text is None and expanded.is_dir():
        jinja_path = expanded / "chat_template.jinja"
        if jinja_path.is_file():
            chat_template_text = jinja_path.read_text(encoding="utf-8")
        else:
            tok_cfg = _read_optional_json(expanded / "tokenizer_config.json")
            if tok_cfg and isinstance(tok_cfg.get("chat_template"), str):
                chat_template_text = tok_cfg["chat_template"]

    if isinstance(chat_template_text, str):
        chat_template_sha256 = sha256_bytes(chat_template_text.encode("utf-8"))
    else:
        chat_template_sha256 = sha256_bytes(b"__NO_CHAT_TEMPLATE__")

    return {
        "model_id": resolved_model_id,
        "model_revision": revision,
        "config_sha256": config_sha256,
        "model_type": model_type,
        "num_hidden_layers": num_hidden_layers,
        "hidden_size": hidden_size,
        "quantization_declared": quantization_declared,
        "chat_template_sha256": chat_template_sha256,
    }


def _validate_numeric_array(arr: Any, name: str, *, expected_ndim: int) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ArtifactValidationError(f"{name} must be a numpy ndarray, got {type(arr).__name__}")
    if arr.dtype == object or not np.issubdtype(arr.dtype, np.floating):
        raise ArtifactValidationError(
            f"{name} must have a floating-point numeric dtype (not {arr.dtype})"
        )
    if arr.ndim != expected_ndim:
        raise ArtifactValidationError(
            f"{name} must be {expected_ndim}D, got shape {arr.shape}"
        )
    if any(dim <= 0 for dim in arr.shape):
        raise ArtifactValidationError(
            f"{name} must have strictly positive dimensions, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
        raise ArtifactValidationError(
            f"{name} contains {n_bad} non-finite value(s) (NaN/Inf)"
        )
    return arr


def _validate_required_provenance(
    metadata: Any,
    *,
    artifact_type: str,
    required_keys: tuple[str, ...],
) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise ArtifactValidationError(f"missing or invalid provenance metadata for {artifact_type}")
    if metadata.get("artifact_type") != artifact_type:
        raise ArtifactValidationError(
            f"expected artifact_type={artifact_type!r}, got {metadata.get('artifact_type')!r}"
        )
    missing = [k for k in required_keys if not metadata.get(k)]
    if missing:
        raise ArtifactValidationError(
            f"{artifact_type} provenance missing required field(s): {', '.join(missing)}"
        )
    return metadata


def _atomic_write_bytes(target: Path, writer_fn) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        writer_fn(tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _load_npz_strict(path: str | Path) -> dict[str, np.ndarray]:
    p = Path(path)
    if not p.is_file():
        raise ArtifactValidationError(f"artifact file not found: {p}")
    try:
        with np.load(p, allow_pickle=False) as archive:
            data = {}
            for key in archive.files:
                try:
                    data[key] = archive[key]
                except ValueError as exc:
                    raise ArtifactValidationError(
                        f"refusing pickled/object array {key!r} in {p} (allow_pickle=False): {exc}"
                    ) from exc
            return data
    except ArtifactValidationError:
        raise
    except ValueError as exc:
        raise ArtifactValidationError(
            f"failed to load {p} with allow_pickle=False: {exc}"
        ) from exc
    except OSError as exc:
        raise ArtifactValidationError(f"cannot read artifact {p}: {exc}") from exc


def _extract_embedded_metadata(npz_data: dict[str, np.ndarray], artifact_path: Path) -> dict[str, Any] | None:
    embedded = None
    if "metadata_json" in npz_data:
        raw = npz_data["metadata_json"]
        if raw.dtype == object or raw.dtype.kind not in ("U", "S"):
            raise ArtifactValidationError("metadata_json must be a non-object string array")
        text = str(raw.item()) if raw.ndim == 0 else "".join(str(x) for x in raw.ravel())
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ArtifactValidationError(f"corrupt metadata_json in {artifact_path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ArtifactValidationError(f"metadata_json in {artifact_path} must be a JSON object")
        embedded = parsed

    sidecar_path = provenance_sidecar_path(artifact_path)
    sidecar = None
    if sidecar_path.is_file():
        try:
            parsed = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ArtifactValidationError(f"corrupt provenance sidecar {sidecar_path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ArtifactValidationError(f"provenance sidecar {sidecar_path} must be a JSON object")
        sidecar = parsed

    if embedded is not None and sidecar is not None and embedded != sidecar:
        raise ArtifactValidationError(
            f"embedded metadata_json does not match provenance sidecar {sidecar_path}"
        )
    return embedded if embedded is not None else sidecar


def build_activation_provenance(
    *,
    model_provenance: dict[str, Any],
    prompts: list[Any],
    prompt_format: str,
    activations: np.ndarray,
    capture_script: str,
    capture_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    arr = _validate_numeric_array(np.asarray(activations, dtype=np.float32), "activations", expected_ndim=3)
    if len(prompts) != arr.shape[0]:
        raise ArtifactValidationError(
            f"prompt count ({len(prompts)}) does not match activations batch size ({arr.shape[0]})"
        )
    if prompt_format not in ("flat", "conversation"):
        raise ArtifactValidationError(f"invalid prompt_format: {prompt_format!r}")

    meta = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "activations",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "capture_script": capture_script,
        "model_id": model_provenance["model_id"],
        "model_revision": model_provenance.get("model_revision", "unspecified"),
        "config_sha256": model_provenance.get("config_sha256"),
        "model_type": model_provenance.get("model_type"),
        "chat_template_sha256": model_provenance["chat_template_sha256"],
        "prompt_format": prompt_format,
        "prompts_sha256": sha256_json(prompts),
        "prompt_count": len(prompts),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "activations_sha256": sha256_array(arr),
        "capture_settings": capture_settings or {"token_position": "last_token"},
        "software_versions": software_versions(),
    }
    return meta


def save_activation_artifact(
    out_path: str | Path,
    activations: np.ndarray,
    prompts: list[Any],
    provenance: dict[str, Any],
    *,
    prompt_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and atomically publish an activation .npz + provenance sidecar."""
    arr = _validate_numeric_array(np.asarray(activations, dtype=np.float32), "activations", expected_ndim=3)
    labels = prompt_labels if prompt_labels is not None else [
        p if isinstance(p, str) else json.dumps(p, ensure_ascii=False)
        for p in prompts
    ]
    if len(labels) != arr.shape[0]:
        raise ArtifactValidationError(
            f"prompt_labels length ({len(labels)}) != activations N ({arr.shape[0]})"
        )

    meta = dict(provenance)
    meta["shape"] = list(arr.shape)
    meta["dtype"] = str(arr.dtype)
    meta["prompt_count"] = arr.shape[0]
    meta["activations_sha256"] = sha256_array(arr)
    _validate_required_provenance(
        meta,
        artifact_type="activations",
        required_keys=(
            "schema_version",
            "model_id",
            "model_revision",
            "chat_template_sha256",
            "prompt_format",
            "prompts_sha256",
            "capture_script",
        ),
    )

    out = Path(out_path)
    meta_json_str = json.dumps(meta, sort_keys=True, ensure_ascii=False)
    # Store prompt strings as Unicode array (never dtype=object -> allow_pickle=False works)
    prompts_unicode = np.asarray([str(x) for x in labels], dtype=str)
    meta_unicode = np.asarray(meta_json_str, dtype=str)

    def _write_npz(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                activations=arr,
                prompts=prompts_unicode,
                metadata_json=meta_unicode,
            )

    _atomic_write_bytes(out, _write_npz)

    # Verify round-trip readback before publishing provenance sidecar
    load_activation_artifact(out, require_provenance=True)

    sidecar = provenance_sidecar_path(out)
    _atomic_write_bytes(
        sidecar,
        lambda tmp: tmp.write_text(
            json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        ),
    )
    return meta


def load_activation_artifact(
    path: str | Path,
    *,
    require_provenance: bool = True,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Load and validate an activation .npz strictly with allow_pickle=False."""
    p = Path(path)
    npz_data = _load_npz_strict(p)
    if "activations" not in npz_data:
        raise ArtifactValidationError(f"{p} is missing required 'activations' array")

    acts = _validate_numeric_array(npz_data["activations"], "activations", expected_ndim=3)
    meta = _extract_embedded_metadata(npz_data, p)

    if require_provenance:
        meta = _validate_required_provenance(
            meta,
            artifact_type="activations",
            required_keys=(
                "schema_version",
                "model_id",
                "model_revision",
                "chat_template_sha256",
                "prompt_format",
                "prompts_sha256",
            ),
        )

    if meta is not None:
        if "shape" in meta and list(acts.shape) != list(meta["shape"]):
            raise ArtifactValidationError(
                f"{p} shape {list(acts.shape)} does not match provenance shape {meta['shape']}"
            )
        if "activations_sha256" in meta:
            actual_hash = sha256_array(acts)
            if actual_hash != meta["activations_sha256"]:
                raise ArtifactValidationError(
                    f"{p} activations SHA-256 mismatch (expected {meta['activations_sha256']}, got {actual_hash})"
                )
        if "prompt_count" in meta and int(meta["prompt_count"]) != acts.shape[0]:
            raise ArtifactValidationError(
                f"{p} prompt_count {meta['prompt_count']} != activations N {acts.shape[0]}"
            )

    return acts, meta


def validate_activation_pair(
    ref_acts: np.ndarray,
    ref_meta: dict[str, Any] | None,
    ben_acts: np.ndarray,
    ben_meta: dict[str, Any] | None,
    *,
    require_provenance: bool = True,
) -> None:
    """Ensure refusal and benign activation artifacts are compatible and bound."""
    _validate_numeric_array(ref_acts, "refusal activations", expected_ndim=3)
    _validate_numeric_array(ben_acts, "benign activations", expected_ndim=3)

    if ref_acts.shape[1:] != ben_acts.shape[1:]:
        raise ArtifactValidationError(
            f"shape mismatch: refusal {ref_acts.shape} vs benign {ben_acts.shape}"
        )

    if not require_provenance and (ref_meta is None or ben_meta is None):
        return

    if ref_meta is None or ben_meta is None:
        raise ArtifactValidationError(
            "both refusal and benign artifacts must include provenance metadata"
        )

    matched_fields = (
        "model_id",
        "model_revision",
        "chat_template_sha256",
        "prompt_format",
        "config_sha256",
    )
    for field in matched_fields:
        r_val = ref_meta.get(field)
        b_val = ben_meta.get(field)
        if r_val != b_val:
            raise ArtifactValidationError(
                f"provenance mismatch on {field!r}: refusal={r_val!r} vs benign={b_val!r}"
            )

    if ref_meta.get("capture_settings") != ben_meta.get("capture_settings"):
        raise ArtifactValidationError(
            f"capture_settings mismatch: refusal={ref_meta.get('capture_settings')!r} "
            f"vs benign={ben_meta.get('capture_settings')!r}"
        )

    if ref_meta.get("prompts_sha256") and ref_meta.get("prompts_sha256") == ben_meta.get("prompts_sha256"):
        raise ArtifactValidationError(
            "refusal and benign artifacts have identical prompts_sha256; cannot compute contrast direction"
        )


def compute_direction_arrays(
    ref_acts: np.ndarray,
    ben_acts: np.ndarray,
    *,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute validated per-layer unit directions, magnitudes, and best layers."""
    if top_k < 1:
        raise ArtifactValidationError(f"top_k must be >= 1, got {top_k}")

    _validate_numeric_array(ref_acts, "refusal activations", expected_ndim=3)
    _validate_numeric_array(ben_acts, "benign activations", expected_ndim=3)
    if ref_acts.shape[1:] != ben_acts.shape[1:]:
        raise ArtifactValidationError(
            f"shape mismatch: refusal {ref_acts.shape} vs benign {ben_acts.shape}"
        )

    mean_ref = np.mean(ref_acts.astype(np.float64), axis=0)  # [L, D]
    mean_ben = np.mean(ben_acts.astype(np.float64), axis=0)  # [L, D]
    diff = mean_ref - mean_ben  # [L, D]
    if not np.all(np.isfinite(diff)):
        raise ArtifactValidationError("computed mean-difference contains non-finite values")

    magnitudes = np.linalg.norm(diff, axis=1)  # [L]
    if not np.all(np.isfinite(magnitudes)):
        raise ArtifactValidationError("computed layer magnitudes contain non-finite values")
    if float(np.max(magnitudes)) <= 1e-8:
        raise ArtifactValidationError(
            "all layer refusal-direction magnitudes are near zero (<= 1e-8); refusing to publish degenerate direction"
        )

    safe_denom = np.where(magnitudes > 1e-8, magnitudes, 1.0)
    normed = np.where(magnitudes[:, None] > 1e-8, diff / safe_denom[:, None], 0.0)
    directions = normed.astype(np.float32)
    magnitudes_f32 = magnitudes.astype(np.float32)

    _validate_numeric_array(directions, "directions", expected_ndim=2)
    _validate_numeric_array(magnitudes_f32, "magnitudes", expected_ndim=1)

    n_layers = int(magnitudes_f32.shape[0])
    order = np.argsort(-magnitudes_f32)
    effective_top_k = min(top_k, n_layers)
    best_layers = order[:effective_top_k].astype(np.int64)

    warnings: list[str] = []
    if n_layers >= 3:
        strongest = int(order[0])
        if strongest == 0:
            warnings.append("layer_0_dominated: strongest direction magnitude is at layer 0")
        elif strongest == n_layers - 1:
            warnings.append("final_layer_dominated: strongest direction magnitude is at the final layer")
    zero_layers = [int(i) for i in range(n_layers) if float(magnitudes_f32[i]) <= 1e-8]
    if zero_layers:
        warnings.append(f"zero_magnitude_layers: {zero_layers}")

    return {
        "directions": directions,
        "magnitudes": magnitudes_f32,
        "best_layers": best_layers,
        "order": order.astype(np.int64),
        "warnings": warnings,
    }


def save_direction_artifact(
    out_path: str | Path,
    *,
    directions: np.ndarray,
    magnitudes: np.ndarray,
    best_layers: np.ndarray,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Validate and atomically publish a direction .npz + provenance sidecar."""
    dirs = _validate_numeric_array(np.asarray(directions, dtype=np.float32), "directions", expected_ndim=2)
    mags = _validate_numeric_array(np.asarray(magnitudes, dtype=np.float32), "magnitudes", expected_ndim=1)
    if dirs.shape[0] != mags.shape[0]:
        raise ArtifactValidationError(
            f"directions layer count ({dirs.shape[0]}) != magnitudes length ({mags.shape[0]})"
        )
    if float(np.max(mags)) <= 1e-8:
        raise ArtifactValidationError("magnitudes are all near zero; refusing to publish")

    best = np.asarray(best_layers, dtype=np.int64)
    if best.ndim != 1 or best.size == 0:
        raise ArtifactValidationError(f"best_layers must be non-empty 1D array, got shape {best.shape}")
    if np.any(best < 0) or np.any(best >= dirs.shape[0]):
        raise ArtifactValidationError(
            f"best_layers contains out-of-range indices for {dirs.shape[0]} layers: {best.tolist()}"
        )

    meta = dict(provenance)
    meta["schema_version"] = SCHEMA_VERSION
    meta["artifact_type"] = "direction"
    meta["num_layers"] = int(dirs.shape[0])
    meta["hidden_dim"] = int(dirs.shape[1])
    meta["directions_sha256"] = sha256_array(dirs)
    meta["magnitudes_sha256"] = sha256_array(mags)
    meta.setdefault("created_at_utc", datetime.now(timezone.utc).isoformat())
    meta.setdefault("software_versions", software_versions())
    _validate_required_provenance(
        meta,
        artifact_type="direction",
        required_keys=("schema_version", "model_id", "model_revision", "chat_template_sha256"),
    )

    out = Path(out_path)
    meta_unicode = np.asarray(json.dumps(meta, sort_keys=True, ensure_ascii=False), dtype=str)

    def _write_npz(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                directions=dirs,
                magnitudes=mags,
                best_layers=best,
                metadata_json=meta_unicode,
            )

    _atomic_write_bytes(out, _write_npz)
    load_direction_artifact(out, require_provenance=True)

    sidecar = provenance_sidecar_path(out)
    _atomic_write_bytes(
        sidecar,
        lambda tmp: tmp.write_text(
            json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        ),
    )
    return meta


def load_direction_artifact(
    path: str | Path,
    *,
    expected_model_id: str | None = None,
    expected_layers: int | None = None,
    expected_hidden_dim: int | None = None,
    require_provenance: bool = False,
) -> dict[str, Any]:
    """Load and validate a direction .npz strictly with allow_pickle=False."""
    p = Path(path)
    npz_data = _load_npz_strict(p)
    for key in ("directions", "magnitudes", "best_layers"):
        if key not in npz_data:
            raise ArtifactValidationError(f"{p} is missing required {key!r} array")

    dirs = _validate_numeric_array(npz_data["directions"], "directions", expected_ndim=2)
    mags = _validate_numeric_array(npz_data["magnitudes"], "magnitudes", expected_ndim=1)
    if dirs.shape[0] != mags.shape[0]:
        raise ArtifactValidationError(
            f"{p} directions layer count ({dirs.shape[0]}) != magnitudes length ({mags.shape[0]})"
        )
    if float(np.max(mags)) <= 1e-8:
        raise ArtifactValidationError(f"{p} has all-zero magnitudes")

    best = npz_data["best_layers"]
    if best.dtype == object or not np.issubdtype(best.dtype, np.integer):
        raise ArtifactValidationError(f"{p} best_layers must be integer dtype, got {best.dtype}")
    if best.ndim != 1 or best.size == 0:
        raise ArtifactValidationError(f"{p} best_layers must be non-empty 1D array, got {best.shape}")
    if np.any(best < 0) or np.any(best >= dirs.shape[0]):
        raise ArtifactValidationError(
            f"{p} best_layers contains out-of-range layer indices for {dirs.shape[0]} layers"
        )

    if expected_layers is not None and dirs.shape[0] != expected_layers:
        raise ArtifactValidationError(
            f"{p} layer count {dirs.shape[0]} does not match expected {expected_layers}"
        )
    if expected_hidden_dim is not None and dirs.shape[1] != expected_hidden_dim:
        raise ArtifactValidationError(
            f"{p} hidden dim {dirs.shape[1]} does not match expected {expected_hidden_dim}"
        )

    meta = _extract_embedded_metadata(npz_data, p)
    if require_provenance:
        meta = _validate_required_provenance(
            meta,
            artifact_type="direction",
            required_keys=("schema_version", "model_id", "model_revision", "chat_template_sha256"),
        )

    if meta is not None:
        if "num_layers" in meta and int(meta["num_layers"]) != dirs.shape[0]:
            raise ArtifactValidationError(
                f"{p} num_layers {meta['num_layers']} != directions shape[0] {dirs.shape[0]}"
            )
        if "hidden_dim" in meta and int(meta["hidden_dim"]) != dirs.shape[1]:
            raise ArtifactValidationError(
                f"{p} hidden_dim {meta['hidden_dim']} != directions shape[1] {dirs.shape[1]}"
            )
        if "directions_sha256" in meta:
            actual_hash = sha256_array(dirs)
            if actual_hash != meta["directions_sha256"]:
                raise ArtifactValidationError(
                    f"{p} directions SHA-256 mismatch (expected {meta['directions_sha256']}, got {actual_hash})"
                )
        if "magnitudes_sha256" in meta:
            actual_mhash = sha256_array(mags)
            if actual_mhash != meta["magnitudes_sha256"]:
                raise ArtifactValidationError(
                    f"{p} magnitudes SHA-256 mismatch (expected {meta['magnitudes_sha256']}, got {actual_mhash})"
                )
        if expected_model_id is not None and meta.get("model_id") != expected_model_id:
            raise ArtifactValidationError(
                f"{p} model_id {meta.get('model_id')!r} does not match expected {expected_model_id!r}"
            )
    elif expected_model_id is not None:
        raise ArtifactValidationError(
            f"{p} lacks provenance metadata required to verify expected_model_id={expected_model_id!r}"
        )

    return {
        "directions": dirs,
        "magnitudes": mags,
        "best_layers": best,
        "provenance": meta,
    }


def verify_activation_matches(
    artifact_path: str | Path,
    *,
    model_ref: str | Path,
    prompts_path: str | Path,
    prompt_format: str | None = None,
    max_prompts: int = 0,
    model_revision: str | None = None,
) -> dict[str, Any]:
    """Verify an existing activation artifact matches the exact model and prompts."""
    acts, meta = load_activation_artifact(artifact_path, require_provenance=True)
    assert meta is not None

    prompts = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
    if max_prompts > 0:
        prompts = prompts[:max_prompts]
    expected_prompts_hash = sha256_json(prompts)
    expected_model = collect_model_provenance(model_ref, model_revision=model_revision)

    if meta.get("model_id") != expected_model["model_id"]:
        raise ArtifactValidationError(
            f"model_id mismatch: artifact has {meta.get('model_id')!r}, expected {expected_model['model_id']!r}"
        )
    if meta.get("model_revision") != expected_model["model_revision"]:
        raise ArtifactValidationError(
            f"model_revision mismatch: artifact has {meta.get('model_revision')!r}, "
            f"expected {expected_model['model_revision']!r}"
        )
    if meta.get("config_sha256") != expected_model["config_sha256"]:
        raise ArtifactValidationError(
            f"config_sha256 mismatch: artifact has {meta.get('config_sha256')!r}, "
            f"expected {expected_model['config_sha256']!r}"
        )
    if meta.get("chat_template_sha256") != expected_model["chat_template_sha256"]:
        raise ArtifactValidationError(
            f"chat_template_sha256 mismatch: artifact has {meta.get('chat_template_sha256')!r}, "
            f"expected {expected_model['chat_template_sha256']!r}"
        )
    if meta.get("prompts_sha256") != expected_prompts_hash:
        raise ArtifactValidationError(
            f"prompts_sha256 mismatch: artifact has {meta.get('prompts_sha256')!r}, "
            f"expected {expected_prompts_hash!r}"
        )
    if prompt_format is not None and meta.get("prompt_format") != prompt_format:
        raise ArtifactValidationError(
            f"prompt_format mismatch: artifact has {meta.get('prompt_format')!r}, expected {prompt_format!r}"
        )
    if acts.shape[0] != len(prompts):
        raise ArtifactValidationError(
            f"sample count mismatch: artifact has {acts.shape[0]}, prompts file has {len(prompts)}"
        )
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    va = sub.add_parser("verify-activation", help="Verify activation .npz integrity and provenance")
    va.add_argument("--artifact", required=True)
    va.add_argument("--model", required=True)
    va.add_argument("--prompts", required=True)
    va.add_argument("--prompt-format", default=None)
    va.add_argument("--max-prompts", type=int, default=0)
    va.add_argument("--model-revision", default=None)

    vd = sub.add_parser("verify-direction", help="Verify direction .npz integrity and provenance")
    vd.add_argument("--artifact", required=True)
    vd.add_argument("--expected-model-id", default=None)
    vd.add_argument("--require-provenance", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "verify-activation":
            meta = verify_activation_matches(
                args.artifact,
                model_ref=args.model,
                prompts_path=args.prompts,
                prompt_format=args.prompt_format,
                max_prompts=args.max_prompts,
                model_revision=args.model_revision,
            )
            print(json.dumps({"status": "ok", "artifact": args.artifact, "shape": meta["shape"]}))
            return 0
        if args.command == "verify-direction":
            loaded = load_direction_artifact(
                args.artifact,
                expected_model_id=args.expected_model_id,
                require_provenance=args.require_provenance,
            )
            print(json.dumps({
                "status": "ok",
                "artifact": args.artifact,
                "shape": list(loaded["directions"].shape),
                "directions_sha256": sha256_array(loaded["directions"]),
            }))
            return 0
    except ArtifactValidationError as exc:
        print(f"ARTIFACT VALIDATION FAILED: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
