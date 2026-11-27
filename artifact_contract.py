#!/usr/bin/env python3
"""Strict artifact and provenance contract for activation and direction files.

All activation and direction .npz artifacts are read with ``allow_pickle=False``
and must contain numeric, finite, non-empty arrays bound to explicit model,
prompt, and capture provenance.  Writers validate inputs and publish atomically
only after all checks pass.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import threading
from typing import Any, Callable, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np


SCHEMA_VERSION = "2.1"
PROVENANCE_SUFFIX = ".provenance.json"
WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth")
WEIGHT_INDEX_SUFFIXES = (".safetensors.index.json", ".bin.index.json")


class ArtifactValidationError(ValueError):
    """Raised when an activation or direction artifact fails validation."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as fh:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(fh, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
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


def _is_weight_index_file(rel_posix: str) -> bool:
    lower = rel_posix.lower()
    return any(lower.endswith(suffix) for suffix in WEIGHT_INDEX_SUFFIXES)


def _is_model_weight_file(rel_posix: str) -> bool:
    lower = rel_posix.lower()
    name = lower.rsplit("/", 1)[-1]
    if _is_weight_index_file(lower):
        return True
    if any(lower.endswith(suffix) for suffix in WEIGHT_FILE_SUFFIXES):
        return True
    if name == "weights.npz" or (name.startswith(("weights.", "model")) and name.endswith(".npz")):
        return True
    return False


def collect_model_weight_identity(model_dir: Path) -> dict[str, Any]:
    """Compute a deterministic SHA-256 manifest over local model weight/index files."""
    manifest: list[dict[str, Any]] = []
    index_entries: list[dict[str, str]] = []

    for dirpath, dirnames, filenames in os.walk(model_dir, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d != "__pycache__"
        )
        cur_dir = Path(dirpath)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = cur_dir / fname
            rel_posix = fpath.relative_to(model_dir).as_posix()
            if not _is_model_weight_file(rel_posix):
                continue
            if fpath.is_symlink() and not fpath.exists():
                raise ArtifactValidationError(f"broken weight symlink in model directory: {fpath}")
            if not fpath.is_file():
                continue
            file_hash = sha256_file(fpath)
            file_size = int(fpath.stat().st_size)
            manifest.append(
                {
                    "path": rel_posix,
                    "size": file_size,
                    "sha256": file_hash,
                }
            )
            if _is_weight_index_file(rel_posix):
                index_entries.append({"path": rel_posix, "sha256": file_hash})

    manifest.sort(key=lambda item: item["path"])
    index_entries.sort(key=lambda item: item["path"])

    if not index_entries:
        weights_index_sha256 = None
    elif len(index_entries) == 1:
        weights_index_sha256 = index_entries[0]["sha256"]
    else:
        weights_index_sha256 = sha256_json(index_entries)

    if manifest:
        weights_identity_source = "local_weight_manifest"
        weights_fingerprint_sha256 = sha256_json(manifest)
    else:
        weights_identity_source = "local_dir_no_weights"
        weights_fingerprint_sha256 = None

    return {
        "weights_identity_source": weights_identity_source,
        "weights_fingerprint_sha256": weights_fingerprint_sha256,
        "weights_index_sha256": weights_index_sha256,
        "weights_file_count": len(manifest),
        "weights_total_bytes": sum(entry["size"] for entry in manifest),
        "weights_manifest": manifest,
    }


def _read_git_head_revision(model_dir: Path) -> str | None:
    git_head = model_dir / ".git" / "HEAD"
    if not git_head.is_file():
        return None
    head_text = git_head.read_text(encoding="utf-8", errors="replace").strip()
    if not head_text:
        return None
    if head_text.startswith("ref:"):
        ref_rel = head_text.split(":", 1)[1].strip()
        ref_file = model_dir / ".git" / ref_rel
        if ref_file.is_file():
            resolved = ref_file.read_text(encoding="utf-8", errors="replace").strip()
            if resolved:
                return resolved
    return head_text


def _normalize_revision(model_revision: str | None) -> str | None:
    if model_revision is None:
        return None
    stripped = str(model_revision).strip()
    return stripped or None


def _loader_accepts_revision(loader: Callable[..., Any]) -> bool | None:
    """Inspect whether ``loader`` can accept a ``revision`` keyword argument.

    Returns ``True`` if an explicit ``revision`` kwarg or ``**kwargs`` exists,
    ``False`` if signature inspection proves ``revision`` is unsupported, or
    ``None`` if the callable's signature cannot be inspected.
    """
    try:
        sig = inspect.signature(loader)
    except (TypeError, ValueError):
        return None
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "revision" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def load_model_with_revision(
    loader: Callable[..., Any],
    model_ref: str | Path,
    *,
    model_revision: str | None = None,
    loader_name: str | None = None,
    **loader_kwargs: Any,
) -> tuple[Any, dict[str, Any]]:
    """Invoke a model/tokenizer loader while enforcing ``revision`` for remote repos.

    For local directories, weights are fingerprinted directly from disk via
    :func:`collect_model_weight_identity` and ``loader`` is invoked without a
    remote ``revision`` kwarg (``revision_enforced_by_loader=False``).

    For non-local identifiers (such as HuggingFace repo IDs) when
    ``model_revision`` is specified, ``revision=<model_revision>`` is passed
    directly to ``loader``.  If the underlying loader cannot accept ``revision``,
    this helper fails loudly with :class:`ArtifactValidationError` rather than
    silently ignoring the pinned revision and loading an unpinned remote ref.
    """
    model_str = str(model_ref)
    pinned_rev = _normalize_revision(model_revision)
    expanded = Path(model_str).expanduser()
    is_local_dir = expanded.is_dir()
    name = loader_name or getattr(loader, "__qualname__", getattr(loader, "__name__", repr(loader)))

    if is_local_dir:
        loaded = loader(model_str, **loader_kwargs)
        return loaded, {
            "is_local": True,
            "model_ref": model_str,
            "requested_revision": pinned_rev,
            "loader_revision": None,
            "revision_enforced_by_loader": False,
        }

    if pinned_rev is None:
        loaded = loader(model_str, **loader_kwargs)
        return loaded, {
            "is_local": False,
            "model_ref": model_str,
            "requested_revision": None,
            "loader_revision": None,
            "revision_enforced_by_loader": False,
        }

    accepts_rev = _loader_accepts_revision(loader)
    if accepts_rev is False:
        raise ArtifactValidationError(
            f"loader {name} does not accept a 'revision' keyword argument and cannot "
            f"enforce --model-revision={pinned_rev!r} for remote model {model_str!r}; "
            f"upgrade the loader or download a pinned local snapshot and pass its "
            f"local directory to --model"
        )

    try:
        loaded = loader(model_str, revision=pinned_rev, **loader_kwargs)
    except TypeError as exc:
        if "revision" in str(exc):
            raise ArtifactValidationError(
                f"loader {name} rejected revision={pinned_rev!r} for remote model "
                f"{model_str!r}: {exc}; upgrade the loader or pass a pinned local "
                f"snapshot directory to --model"
            ) from exc
        raise

    return loaded, {
        "is_local": False,
        "model_ref": model_str,
        "requested_revision": pinned_rev,
        "loader_revision": pinned_rev,
        "revision_enforced_by_loader": True,
    }


def collect_model_provenance(
    model_ref: str | Path,
    *,
    model_id: str | None = None,
    model_revision: str | None = None,
    tokenizer: Any | None = None,
    revision_enforced_by_loader: bool = False,
) -> dict[str, Any]:
    """Build canonical model, weight-manifest, and chat-template provenance metadata.

    When ``model_ref`` is a local directory, every weight/shard file (e.g.
    ``*.safetensors``, ``*.bin``, ``*.gguf``, ``*.pt``, ``*.pth``, MLX
    ``weights*.npz``) and shard index (``*.safetensors.index.json``,
    ``*.bin.index.json``) is fingerprinted by sorted relative path, size, and
    SHA-256 alongside ``config.json`` and ``chat_template``.

    When ``model_ref`` is a non-local identifier (such as a remote HuggingFace
    repo ID), local weight bytes are unavailable offline; provenance records
    ``weights_identity_source`` as ``"remote_repo_revision"`` (when
    ``model_revision`` is explicitly pinned) or ``"remote_repo_unpinned"``,
    and records ``revision_enforced_by_loader`` honestly (``True`` only when
    the loader call actually enforced ``revision=...``).
    """
    model_str = str(model_ref)
    norm_revision = _normalize_revision(model_revision)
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
        weight_identity = collect_model_weight_identity(expanded)
        enforced_flag = False
    else:
        weight_identity = {
            "weights_identity_source": (
                "remote_repo_revision" if norm_revision else "remote_repo_unpinned"
            ),
            "weights_fingerprint_sha256": None,
            "weights_index_sha256": None,
            "weights_file_count": 0,
            "weights_total_bytes": 0,
            "weights_manifest": None,
        }
        enforced_flag = bool(revision_enforced_by_loader and norm_revision)

    revision = norm_revision
    if not revision and expanded.is_dir():
        revision = _read_git_head_revision(expanded)
    if not revision:
        weights_fp = weight_identity["weights_fingerprint_sha256"]
        if weights_fp:
            revision = sha256_json(
                {
                    "config_sha256": config_sha256,
                    "weights_fingerprint_sha256": weights_fp,
                }
            )[:16]
        elif config_sha256:
            revision = config_sha256[:16]
        else:
            revision = "unspecified"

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
        "revision_enforced_by_loader": enforced_flag,
        "config_sha256": config_sha256,
        "weights_identity_source": weight_identity["weights_identity_source"],
        "weights_fingerprint_sha256": weight_identity["weights_fingerprint_sha256"],
        "weights_index_sha256": weight_identity["weights_index_sha256"],
        "weights_file_count": weight_identity["weights_file_count"],
        "weights_total_bytes": weight_identity["weights_total_bytes"],
        "weights_manifest": weight_identity["weights_manifest"],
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


def _fsync_file(path: Path) -> None:
    try:
        with path.open("rb") as fh:
            os.fsync(fh.fileno())
    except OSError:
        pass


def _fsync_dir(directory: Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _backup_existing(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return True


_TARGET_LOCKS_GUARD = threading.Lock()
_TARGET_LOCKS: dict[Path, threading.Lock] = {}


def _canonical_target_path(target_npz: str | Path) -> Path:
    p = Path(target_npz)
    return p.parent.resolve() / p.name


def _artifact_lock_path(resolved_target: Path) -> Path:
    return resolved_target.with_name(f".{resolved_target.name}.lock")


def _get_inprocess_target_lock(resolved_target: Path) -> threading.Lock:
    with _TARGET_LOCKS_GUARD:
        lock = _TARGET_LOCKS.get(resolved_target)
        if lock is None:
            lock = threading.Lock()
            _TARGET_LOCKS[resolved_target] = lock
        return lock


@contextmanager
def _exclusive_artifact_lock(target_npz: str | Path) -> Iterator[None]:
    """Serialize same-path publishes and sidecar repairs across threads and processes.

    Acquires an in-process per-target ``threading.Lock`` keyed by the resolved
    target path followed by an exclusive POSIX ``fcntl.flock`` on an adjacent
    dot-lockfile.  The lockfile is intentionally never unlinked on release to
    prevent the POSIX unlink/recreate flock race.
    """
    p = Path(target_npz)
    p.parent.mkdir(parents=True, exist_ok=True)
    resolved = _canonical_target_path(p)
    thread_lock = _get_inprocess_target_lock(resolved)
    lock_path = _artifact_lock_path(resolved)

    with thread_lock:
        if fcntl is None:
            yield
            return
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            os.close(fd)


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if st.st_ino == 0:
        return None
    return (st.st_dev, st.st_ino)


def _current_file_matches_installed(
    target_npz: Path,
    *,
    expected_sha256: str,
    expected_identity: tuple[int, int] | None,
) -> bool:
    """Return True only if ``target_npz`` still holds the exact file this writer installed."""
    try:
        st = target_npz.stat()
    except OSError:
        return False
    if expected_identity is not None and st.st_ino != 0:
        if (st.st_dev, st.st_ino) != expected_identity:
            return False
    try:
        return sha256_file(target_npz) == expected_sha256
    except OSError:
        return False


def _publish_artifact_pair(
    target_npz: Path,
    *,
    write_npz: Callable[[Path], None],
    meta: dict[str, Any],
    validator: Callable[[Path], Any],
) -> None:
    """Stage, strictly validate, and atomically publish an authoritative .npz artifact.

    Every ``.npz`` embeds its canonical ``metadata_json`` provenance alongside
    the arrays and their SHA-256 digests.  Both the staged ``.npz`` and its
    companion ``.provenance.json`` informational mirror are written and fsynced
    in an isolated staging directory on the target filesystem and verified
    strictly (including exact sidecar parity) BEFORE touching any live target.

    Same-target publishes (and ``verify_sidecar_sync(..., repair=True)`` calls)
    are serialized under an exclusive per-target lock (in-process
    ``threading.Lock`` + cross-process ``fcntl.flock`` keyed by the resolved
    target path) so concurrent writers cannot interleave mid-publish.

    **Single-rename atomic commit point:** ``os.replace(staged_npz, target_npz)``
    commits the complete, self-contained artifact in one atomic POSIX rename.
    The companion ``.provenance.json`` mirror is then refreshed:
      - If a caught Python exception occurs during the mirror replace, the
        prior ``.npz`` is rolled back ONLY if the currently installed
        ``target_npz`` still matches the exact SHA-256 digest and file identity
        installed by THIS writer (defense-in-depth so an older writer can never
        roll back over a newer committed artifact), and the exception is raised.
      - If the writer is terminated abruptly (e.g. ``SIGKILL`` / ``os._exit``)
        at ANY syscall boundary—including right between the ``.npz`` rename and
        the sidecar mirror refresh—the active ``.npz`` remains 100% readable,
        complete, and provenance-verified because readers treat embedded
        ``metadata_json`` inside ``.npz`` as the sole atomic authority.
    """
    target_npz.parent.mkdir(parents=True, exist_ok=True)
    target_sidecar = provenance_sidecar_path(target_npz)

    with _exclusive_artifact_lock(target_npz):
        stage_dir = Path(
            tempfile.mkdtemp(prefix=f".{target_npz.name}.stage.", dir=str(target_npz.parent))
        )
        try:
            staged_npz = stage_dir / target_npz.name
            staged_sidecar = provenance_sidecar_path(staged_npz)

            write_npz(staged_npz)
            _fsync_file(staged_npz)

            sidecar_text = json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            with staged_sidecar.open("w", encoding="utf-8") as fh:
                fh.write(sidecar_text)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

            # Validate the NEW staged .npz (and exact staged sidecar parity)
            # BEFORE touching either live target path.
            validator(staged_npz)

            installed_npz_sha256 = sha256_file(staged_npz)
            installed_npz_identity = _file_identity(staged_npz)

            backup_npz = stage_dir / f"{target_npz.name}.bak"
            had_backup_npz = _backup_existing(target_npz, backup_npz)

            npz_replaced = False
            sidecar_replaced = False
            try:
                # Sole atomic commit point for the authoritative self-contained .npz.
                os.replace(staged_npz, target_npz)
                npz_replaced = True
                # Refresh the human-readable .provenance.json informational mirror.
                os.replace(staged_sidecar, target_sidecar)
                sidecar_replaced = True
            except BaseException:
                if npz_replaced and not sidecar_replaced:
                    if _current_file_matches_installed(
                        target_npz,
                        expected_sha256=installed_npz_sha256,
                        expected_identity=installed_npz_identity,
                    ):
                        try:
                            if had_backup_npz:
                                os.replace(backup_npz, target_npz)
                            else:
                                target_npz.unlink(missing_ok=True)
                            _fsync_dir(target_npz.parent)
                        except OSError:
                            pass
                raise

            _fsync_dir(target_npz.parent)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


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


def _extract_embedded_metadata(
    npz_data: dict[str, np.ndarray],
    artifact_path: Path,
    *,
    strict_sidecar: bool = False,
) -> dict[str, Any] | None:
    """Extract authoritative provenance metadata from an artifact archive.

    When ``metadata_json`` is embedded inside the ``.npz``, it is atomically
    bound to the archive's arrays via a single ``os.replace`` commit and serves
    as the authoritative provenance source.  Under default reads
    (``strict_sidecar=False``), a missing, stale, or modified companion
    ``.provenance.json`` mirror (for example after an abrupt ``SIGKILL``
    between the ``.npz`` rename and sidecar refresh) never invalidates or
    overrides the authoritative embedded provenance.

    Pass ``strict_sidecar=True`` (or use :func:`verify_sidecar_sync`) to
    require that ``.provenance.json`` exists, parses cleanly, and matches the
    embedded metadata exactly.  For legacy ``.npz`` files that lack embedded
    ``metadata_json``, the companion sidecar is still read strictly as the sole
    metadata source.
    """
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

    if embedded is not None and not strict_sidecar:
        return embedded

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
    elif strict_sidecar:
        raise ArtifactValidationError(f"missing provenance sidecar {sidecar_path}")

    if embedded is not None and sidecar is not None and embedded != sidecar:
        raise ArtifactValidationError(
            f"embedded metadata_json does not match provenance sidecar {sidecar_path}"
        )
    return embedded if embedded is not None else sidecar


def verify_sidecar_sync(
    artifact_path: str | Path,
    *,
    repair: bool = False,
) -> dict[str, Any]:
    """Verify (and optionally atomically repair) the ``.provenance.json`` mirror.

    Validates the ``.npz`` artifact strictly from its authoritative embedded
    ``metadata_json`` first so a corrupt ``.npz`` can never be used to repair
    a sidecar.  When ``repair=True``, acquires the same exclusive per-target
    lock used by artifact publication so repair cannot interleave with or
    clobber a concurrent publish to the same path.
    """
    p = Path(artifact_path)
    if repair and not p.parent.is_dir():
        raise ArtifactValidationError(f"artifact file not found: {p}")

    lock_ctx = _exclusive_artifact_lock(p) if repair else nullcontext()
    with lock_ctx:
        npz_data = _load_npz_strict(p)
        embedded = _extract_embedded_metadata(npz_data, p, strict_sidecar=False)
        if not isinstance(embedded, dict) or "metadata_json" not in npz_data:
            raise ArtifactValidationError(
                f"{p} lacks embedded metadata_json required to verify/sync provenance sidecar"
            )

        art_type = embedded.get("artifact_type")
        if art_type == "activations":
            _, meta = load_activation_artifact(p, require_provenance=True, strict_sidecar=False)
        elif art_type == "direction":
            meta = load_direction_artifact(p, require_provenance=True, strict_sidecar=False)["provenance"]
        else:
            raise ArtifactValidationError(
                f"{p} has unsupported artifact_type={art_type!r} in embedded metadata_json"
            )
        assert meta is not None

        observed_npz_sha256 = sha256_file(p)
        observed_npz_identity = _file_identity(p)

        sidecar_path = provenance_sidecar_path(p)
        in_sync = False
        mismatch_reason = None
        if not sidecar_path.is_file():
            mismatch_reason = f"missing provenance sidecar {sidecar_path}"
        else:
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                mismatch_reason = f"corrupt provenance sidecar {sidecar_path}: {exc}"
            else:
                if not isinstance(sidecar, dict):
                    mismatch_reason = f"provenance sidecar {sidecar_path} must be a JSON object"
                elif sidecar != meta:
                    mismatch_reason = f"embedded metadata_json does not match provenance sidecar {sidecar_path}"
                else:
                    in_sync = True

        if in_sync:
            return {
                "status": "ok",
                "artifact": str(p),
                "sidecar": str(sidecar_path),
                "artifact_type": art_type,
            }

        if not repair:
            raise ArtifactValidationError(mismatch_reason or f"sidecar out of sync for {p}")

        sidecar_text = json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{sidecar_path.name}.sync.",
            dir=str(sidecar_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(sidecar_text)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            if not _current_file_matches_installed(
                p,
                expected_sha256=observed_npz_sha256,
                expected_identity=observed_npz_identity,
            ):
                raise ArtifactValidationError(
                    f"artifact {p} changed during sidecar repair; refusing to overwrite provenance mirror"
                )
            os.replace(tmp_path, sidecar_path)
            _fsync_dir(sidecar_path.parent)
        finally:
            tmp_path.unlink(missing_ok=True)

        return {
            "status": "repaired",
            "artifact": str(p),
            "sidecar": str(sidecar_path),
            "artifact_type": art_type,
            "previous_issue": mismatch_reason,
        }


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
        "revision_enforced_by_loader": bool(model_provenance.get("revision_enforced_by_loader", False)),
        "config_sha256": model_provenance.get("config_sha256"),
        "weights_identity_source": model_provenance.get("weights_identity_source"),
        "weights_fingerprint_sha256": model_provenance.get("weights_fingerprint_sha256"),
        "weights_index_sha256": model_provenance.get("weights_index_sha256"),
        "weights_file_count": model_provenance.get("weights_file_count", 0),
        "weights_total_bytes": model_provenance.get("weights_total_bytes", 0),
        "weights_manifest": model_provenance.get("weights_manifest"),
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

    _publish_artifact_pair(
        out,
        write_npz=_write_npz,
        meta=meta,
        validator=lambda staged: load_activation_artifact(
            staged,
            require_provenance=True,
            strict_sidecar=True,
        ),
    )
    return meta


def load_activation_artifact(
    path: str | Path,
    *,
    require_provenance: bool = True,
    strict_sidecar: bool = False,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Load and validate an activation .npz strictly with allow_pickle=False."""
    p = Path(path)
    npz_data = _load_npz_strict(p)
    if "activations" not in npz_data:
        raise ArtifactValidationError(f"{p} is missing required 'activations' array")

    acts = _validate_numeric_array(npz_data["activations"], "activations", expected_ndim=3)
    meta = _extract_embedded_metadata(npz_data, p, strict_sidecar=strict_sidecar)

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
        "revision_enforced_by_loader",
        "chat_template_sha256",
        "prompt_format",
        "config_sha256",
        "weights_identity_source",
        "weights_fingerprint_sha256",
        "weights_index_sha256",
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

    _publish_artifact_pair(
        out,
        write_npz=_write_npz,
        meta=meta,
        validator=lambda staged: load_direction_artifact(
            staged,
            require_provenance=True,
            strict_sidecar=True,
        ),
    )
    return meta


def _verify_model_provenance_matches(
    meta: dict[str, Any],
    expected_model: dict[str, Any],
) -> None:
    checked_fields = (
        "model_id",
        "model_revision",
        "config_sha256",
        "weights_identity_source",
        "weights_fingerprint_sha256",
        "weights_index_sha256",
        "chat_template_sha256",
    )
    for field in checked_fields:
        actual = meta.get(field)
        expected = expected_model.get(field)
        if actual != expected:
            raise ArtifactValidationError(
                f"{field} mismatch: artifact has {actual!r}, expected {expected!r}"
            )


def load_direction_artifact(
    path: str | Path,
    *,
    expected_model_id: str | None = None,
    expected_model_ref: str | Path | None = None,
    expected_model_revision: str | None = None,
    expected_layers: int | None = None,
    expected_hidden_dim: int | None = None,
    require_provenance: bool = False,
    strict_sidecar: bool = False,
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

    meta = _extract_embedded_metadata(npz_data, p, strict_sidecar=strict_sidecar)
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
        if expected_model_ref is not None:
            expected_model = collect_model_provenance(
                expected_model_ref,
                model_revision=expected_model_revision,
            )
            _verify_model_provenance_matches(meta, expected_model)
    elif expected_model_id is not None:
        raise ArtifactValidationError(
            f"{p} lacks provenance metadata required to verify expected_model_id={expected_model_id!r}"
        )
    elif expected_model_ref is not None:
        raise ArtifactValidationError(
            f"{p} lacks provenance metadata required to verify expected_model_ref={str(expected_model_ref)!r}"
        )

    return {
        "directions": dirs,
        "magnitudes": mags,
        "best_layers": best,
        "provenance": meta,
    }


def verify_direction_matches(
    artifact_path: str | Path,
    *,
    model_ref: str | Path,
    model_revision: str | None = None,
    expected_layers: int | None = None,
    expected_hidden_dim: int | None = None,
) -> dict[str, Any]:
    """Verify a direction artifact matches the exact target model and weights."""
    return load_direction_artifact(
        artifact_path,
        expected_model_ref=model_ref,
        expected_model_revision=model_revision,
        expected_layers=expected_layers,
        expected_hidden_dim=expected_hidden_dim,
        require_provenance=True,
    )


def verify_activation_matches(
    artifact_path: str | Path,
    *,
    model_ref: str | Path,
    prompts_path: str | Path,
    prompt_format: str | None = None,
    max_prompts: int = 0,
    model_revision: str | None = None,
) -> dict[str, Any]:
    """Verify an existing activation artifact matches the exact model, weights, and prompts."""
    acts, meta = load_activation_artifact(artifact_path, require_provenance=True)
    assert meta is not None

    prompts = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
    if max_prompts > 0:
        prompts = prompts[:max_prompts]
    expected_prompts_hash = sha256_json(prompts)
    expected_model = collect_model_provenance(model_ref, model_revision=model_revision)

    _verify_model_provenance_matches(meta, expected_model)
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
    vd.add_argument("--model", default=None, help="Verify direction provenance and weight fingerprint against model")
    vd.add_argument("--model-revision", default=None)
    vd.add_argument("--require-provenance", action="store_true")

    vs = sub.add_parser(
        "verify-sidecar",
        help="Verify (or atomically repair) the informational .provenance.json mirror against embedded .npz provenance",
    )
    vs.add_argument("--artifact", required=True)
    vs.add_argument(
        "--repair",
        action="store_true",
        help="Atomically rewrite a missing/stale .provenance.json mirror from the validated .npz embedded metadata",
    )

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
                expected_model_ref=args.model,
                expected_model_revision=args.model_revision,
                require_provenance=args.require_provenance or bool(args.model),
            )
            print(json.dumps({
                "status": "ok",
                "artifact": args.artifact,
                "shape": list(loaded["directions"].shape),
                "directions_sha256": sha256_array(loaded["directions"]),
            }))
            return 0
        if args.command == "verify-sidecar":
            result = verify_sidecar_sync(args.artifact, repair=args.repair)
            print(json.dumps(result))
            return 0
    except ArtifactValidationError as exc:
        print(f"ARTIFACT VALIDATION FAILED: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
