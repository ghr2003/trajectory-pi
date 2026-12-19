"""Content-addressed replay & independent visual verifier caching with immutable verdict history.

Design guarantees:
- Replay cache key binds ALL frozen Pass-1 inputs, formal reset, ordered committed prefix contents,
  replay/triptych/closeup code versions, end_step, and fps — computed BEFORE running replay().
- Verifier cache key binds replay_cache_key, blinded facts/proportions/window, every image SHA-256,
  model/provider/thinking, and verifier prompt/code SHA-256.
- Caches structured verdicts (PASS / UNKNOWN / NEEDS_REVISION) to prevent re-rolling on identical
  evidence; NEVER caches transport errors or skipped verdicts.
- Preserves EVERY verdict immutably under ``verdict_history/`` (never overwrites audit trail).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CACHEABLE_VERDICT_STATUSES = frozenset({"PASS", "UNKNOWN", "NEEDS_REVISION"})
_NON_CACHEABLE_UNKNOWN_MARKERS = (
    "verifier_invocation_or_parse_error",
    "missing_composite_triptych_images",
    "composite triptych review images missing",
    "verifier_skipped",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_json(path: Path, doc: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_file():
            doc = json.loads(path.read_text(encoding="utf-8"))
            return doc if isinstance(doc, dict) else None
    except (OSError, ValueError):
        return None
    return None


def _hash_optional_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        return sha256_file(path)
    except OSError:
        return None


def _resolve_formal_reset_hashes(config_path: Path) -> dict[str, str | None]:
    cfg_doc = _read_json_safe(config_path)
    if not isinstance(cfg_doc, Mapping):
        return {}
    fr = cfg_doc.get("formal_reset")
    if not isinstance(fr, Mapping):
        return {}
    out: dict[str, str | None] = {"declared_sha256": str(fr.get("sha256") or "") or None}
    raw_p = fr.get("path")
    if isinstance(raw_p, str) and raw_p.strip():
        p = Path(raw_p.strip())
        if not p.is_absolute():
            p = (config_path.parent / p).resolve()
        out["receipt_file_sha256"] = _hash_optional_file(p)
        rdoc = _read_json_safe(p)
        if isinstance(rdoc, Mapping):
            out["state_sha256"] = str(rdoc.get("state_sha256") or "") or None
            arrs = rdoc.get("arrays")
            if isinstance(arrs, Mapping) and isinstance(arrs.get("path"), str):
                ap = Path(arrs["path"])
                if not ap.is_absolute():
                    ap = (p.parent / ap).resolve()
                out["arrays_file_sha256"] = _hash_optional_file(ap)
    return out


def compute_replay_cache_key(
    *,
    clip: str | Path,
    config: str | Path,
    reference: str | Path,
    prefix_dirs: Sequence[str | Path],
    end_step: int | None = None,
    fps: int = 30,
    closeup_version: str | None = None,
    final_review: bool = False,
    request_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute a complete content-addressed cache key BEFORE running replay()."""
    clip_p = Path(clip).resolve()
    clip_dir = clip_p.parent if clip_p.is_file() else clip_p
    cfg_p = Path(config).resolve()
    ref_p = Path(reference).resolve()
    req_p = Path(request_path).resolve() if request_path is not None and str(request_path).strip() else None

    frozen_inputs: dict[str, Any] = {
        "clip_json_sha256": _hash_optional_file(clip_dir / "clip.json"),
        "clip_trajectory_sha256": _hash_optional_file(clip_dir / "trajectory.npz"),
        "config_sha256": _hash_optional_file(cfg_p),
        "reference_sha256": _hash_optional_file(ref_p),
        "formal_reset": _resolve_formal_reset_hashes(cfg_p),
    }

    ordered_prefixes: list[dict[str, Any]] = []
    for raw_pd in prefix_dirs:
        pdir = Path(raw_pd).resolve()
        files_h: dict[str, str] = {}
        if pdir.is_dir():
            # Recursively hash all non-temporary files inside each committed native/ prefix dir
            # (RECEIPT.json, END.json, trace.jsonl.gz, COMMAND/COMMAND.json, COMMAND/*.npz, etc.).
            for fp in sorted(pdir.rglob("*"), key=lambda p: p.relative_to(pdir).as_posix()):
                if not fp.is_file():
                    continue
                if fp.name.startswith(".") and fp.name.endswith(".tmp"):
                    continue
                rel_posix = fp.relative_to(pdir).as_posix()
                files_h[rel_posix] = sha256_file(fp)
        ordered_prefixes.append({"name": pdir.name, "files": files_h})

    code_versions = {
        "bimanual_replay_sha256": _hash_optional_file(_REPO_ROOT / "core" / "sim" / "bimanual_replay.py"),
        "review_triptych_sha256": _hash_optional_file(_REPO_ROOT / "core" / "review" / "review_triptych.py"),
        "review_video_stream_sha256": _hash_optional_file(_REPO_ROOT / "core" / "review" / "_video_stream.py"),
        "fps": int(fps),
        "end_step": int(end_step) if end_step is not None else None,
    }
    components = {
        "schema": "trajectory.replay_cache_key.v1",
        "frozen_inputs": frozen_inputs,
        "ordered_prefixes": ordered_prefixes,
        "code_versions": code_versions,
    }
    core_key = _canonical_sha256(components)
    closeup_key = _canonical_sha256({
        "replay_cache_key": core_key,
        "closeup_roi_sha256": _hash_optional_file(_REPO_ROOT / "core" / "review" / "closeup_roi.py"),
        "closeup_version": str(closeup_version or ""),
    })
    final_review_key = _canonical_sha256({
        "replay_cache_key": core_key,
        "request_sha256": _hash_optional_file(req_p),
        "frozen_final_review_sha256": _hash_optional_file(_REPO_ROOT / "core" / "frozen" / "final_review.py"),
        "frozen_phase_interactions_sha256": _hash_optional_file(_REPO_ROOT / "core" / "frozen" / "phase_interactions.py"),
        "final_review_requested": bool(final_review),
    })
    return {
        "replay_cache_key": core_key,
        "closeup_cache_key": closeup_key,
        "final_review_cache_key": final_review_key,
        "components": components,
    }


def write_replay_cache_manifest(
    out_dir: Path,
    replay_cache_key: str,
    *,
    rel_paths: Sequence[str],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    file_hashes: dict[str, str] = {}
    for rel in rel_paths:
        fp = out_dir / rel
        if fp.is_file():
            file_hashes[str(rel)] = sha256_file(fp)
    doc: dict[str, Any] = {
        "schema": "trajectory.replay_cache_manifest.v1",
        "replay_cache_key": str(replay_cache_key),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_hashes": file_hashes,
    }
    if isinstance(extra, Mapping):
        doc.update(dict(extra))
    return _atomic_write_json(out_dir / "REPLAY_CACHE_KEY.json", doc)


def verify_replay_cache(
    out_dir: Path,
    expected_key: str,
    *,
    expected_closeup_key: str | None = None,
    expected_final_review_key: str | None = None,
    require_triptych: bool = True,
    require_closeups: bool = False,
    require_final_review: bool = False,
) -> dict[str, Any] | None:
    """Return verified cache manifest iff key, replay RESULT integrity, and all required files match SHA-256."""
    manifest = _read_json_safe(out_dir / "REPLAY_CACHE_KEY.json")
    if not isinstance(manifest, Mapping):
        return None
    if str(manifest.get("replay_cache_key") or "") != str(expected_key):
        return None
    if require_closeups and expected_closeup_key is not None:
        if str(manifest.get("closeup_cache_key") or "") != str(expected_closeup_key):
            return None
    if require_final_review and expected_final_review_key is not None:
        if str(manifest.get("final_review_cache_key") or "") != str(expected_final_review_key):
            return None
    recorded_hashes = manifest.get("file_hashes")
    if not isinstance(recorded_hashes, Mapping) or not recorded_hashes:
        return None

    required = ["replay/RESULT.json"]
    if require_triptych:
        required.extend(["REVIEW_DEVIATION_REPORT.json", "REVIEW_TRIPTYCH_PREVIEW.png"])
    if require_closeups:
        required.append("blind_closeups/BLIND_CLOSEUP_MANIFEST.json")
    if require_final_review:
        required.append("replay/FINAL_REVIEW.json")

    for rel in required:
        if rel not in recorded_hashes:
            return None
        fp = out_dir / rel
        if not fp.is_file():
            return None
        if sha256_file(fp) != str(recorded_hashes[rel]):
            return None

    # Verify all other recorded files that are present haven't drifted
    for rel, exp_sha in recorded_hashes.items():
        fp = out_dir / str(rel)
        if not fp.is_file():
            return None
        if sha256_file(fp) != str(exp_sha):
            return None

    res_doc = _read_json_safe(out_dir / "replay" / "RESULT.json")
    if not isinstance(res_doc, Mapping) or res_doc.get("all_states_identical") is not True:
        return None
    return dict(manifest)


def compute_verifier_cache_key(
    *,
    replay_cache_key: str | None,
    bundle_facts: Mapping[str, Any],
    bundle_props: Mapping[str, Any],
    reference_window_s: Sequence[float],
    image_paths: Sequence[str | Path],
    provider: str,
    model: str,
    thinking: str,
) -> str:
    """Compute full content-addressed verifier cache key binding facts, images, model, and prompt."""
    img_hashes: list[str] = []
    for raw_p in image_paths:
        p = Path(raw_p)
        img_hashes.append(_hash_optional_file(p) or "missing")
    payload = {
        "schema": "trajectory.verifier_cache_key.v1",
        "replay_cache_key": str(replay_cache_key or ""),
        "reference_window_s": [round(float(reference_window_s[0]), 6), round(float(reference_window_s[1]), 6)],
        "facts_sha256": _canonical_sha256(bundle_facts),
        "props_sha256": _canonical_sha256(bundle_props),
        "images": img_hashes,
        "provider": str(provider),
        "model": str(model),
        "thinking": str(thinking),
        "verifier_prompt_sha256": _hash_optional_file(_REPO_ROOT / "verifier" / "prompts.py"),
        "verifier_adapter_sha256": _hash_optional_file(_REPO_ROOT / "verifier" / "adapter.py"),
    }
    return _canonical_sha256(payload)


def is_cacheable_verifier_verdict(verdict_doc: Mapping[str, Any]) -> bool:
    """Return True iff verdict is a genuine structured review result (never transport/parse/missing-image fallback)."""
    if not isinstance(verdict_doc, Mapping):
        return False
    status = str(verdict_doc.get("overall_status") or "").strip().upper()
    if status not in _CACHEABLE_VERDICT_STATUSES:
        return False
    if verdict_doc.get("skipped") is True or verdict_doc.get("fallback_on_error") is True:
        return False
    reason_s = str(verdict_doc.get("reason") or "").strip().lower()
    if reason_s and (status == "UNKNOWN" or any(m in reason_s for m in _NON_CACHEABLE_UNKNOWN_MARKERS)):
        return False
    if status == "UNKNOWN":
        findings = verdict_doc.get("findings") or ()
        for f in findings:
            if not isinstance(f, Mapping):
                continue
            disc = str(f.get("objective_discrepancy") or "").strip().lower()
            if any(m in disc for m in _NON_CACHEABLE_UNKNOWN_MARKERS):
                return False
    return True


def lookup_verifier_cache(out_dir: Path, verifier_cache_key: str) -> dict[str, Any] | None:
    cache_doc = _read_json_safe(out_dir / "VERIFIER_CACHE.json")
    if not isinstance(cache_doc, Mapping):
        return None
    entries = cache_doc.get("entries")
    if not isinstance(entries, Mapping):
        return None
    rec = entries.get(str(verifier_cache_key))
    if not isinstance(rec, Mapping):
        return None
    verdict = rec.get("verdict")
    if not isinstance(verdict, Mapping):
        return None
    if not is_cacheable_verifier_verdict(verdict):
        return None
    return dict(rec)


def record_verifier_verdict(
    out_dir: Path,
    verifier_cache_key: str,
    verdict_doc: Mapping[str, Any],
) -> Path:
    """Persist immutable verdict_history entry and update VERIFIER_CACHE.json for cacheable statuses."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    hist_dir = out_dir / "verdict_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    hist_path = hist_dir / f"{ts}_{verifier_cache_key[:16]}.json"
    archive_entry = {
        "schema": "trajectory.verifier_history_entry.v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "verifier_cache_key": str(verifier_cache_key),
        "verdict": dict(verdict_doc),
    }
    _atomic_write_json(hist_path, archive_entry)

    if is_cacheable_verifier_verdict(verdict_doc):
        cache_path = out_dir / "VERIFIER_CACHE.json"
        cache_doc = _read_json_safe(cache_path) or {"schema": "trajectory.verifier_cache.v1", "entries": {}}
        entries = dict(cache_doc.get("entries") or {})
        entries[str(verifier_cache_key)] = {
            "verifier_cache_key": str(verifier_cache_key),
            "recorded_at_utc": archive_entry["recorded_at_utc"],
            "history_path": str(hist_path),
            "verdict": dict(verdict_doc),
        }
        cache_doc["entries"] = entries
        _atomic_write_json(cache_path, cache_doc)
    return hist_path


__all__ = [
    "compute_replay_cache_key",
    "compute_verifier_cache_key",
    "is_cacheable_verifier_verdict",
    "lookup_verifier_cache",
    "record_verifier_verdict",
    "sha256_file",
    "verify_replay_cache",
    "write_replay_cache_manifest",
]
