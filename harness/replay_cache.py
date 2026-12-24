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
import re
import shutil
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


_ALLOWED_SEED_CORE_RELS: frozenset[str] = frozenset({
    "replay/RESULT.json",
    "replay/TRANSITIONS.npz",
    "replay/rollout.npz",
    "replay/retarget.npz",
    "replay/states.jsonl.gz",
    "REVIEW_DEVIATION_REPORT.json",
    "REVIEW_TRIPTYCH_PREVIEW.png",
    "REVIEW_TRIPTYCH.mp4",
})
_ALLOWED_SEED_CLOSEUP_EXACT: frozenset[str] = frozenset({
    "blind_closeups/BLIND_CLOSEUP_MANIFEST.json",
})
_ALLOWED_SEED_CLOSEUP_IMG_RE = re.compile(r"^blind_closeups/BLIND_CLOSEUP_[0-9]+\.(?:jpg|jpeg|png)$")
_FINAL_REVIEW_REL = "replay/FINAL_REVIEW.json"


def _is_safe_cache_relpath(rel: str) -> bool:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = Path(rel).parts
    return bool(parts) and all(p not in ("", ".", "..") for p in parts)


def _has_symlink_component(base_dir: Path, rel: str) -> bool:
    if base_dir.is_symlink():
        return True
    cur = base_dir
    for part in Path(rel).parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _classify_allowed_seed_rel(rel: str) -> str | None:
    """Return 'core' | 'closeup' | 'final_review' if ``rel`` is strictly allowlisted, else None."""
    if not _is_safe_cache_relpath(rel):
        return None
    if rel in _ALLOWED_SEED_CORE_RELS:
        return "core"
    if rel in _ALLOWED_SEED_CLOSEUP_EXACT or _ALLOWED_SEED_CLOSEUP_IMG_RE.fullmatch(rel):
        return "closeup"
    if rel == _FINAL_REVIEW_REL:
        return "final_review"
    return None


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
    if out_dir.is_symlink() or not out_dir.is_dir():
        return None
    manifest_fp = out_dir / "REPLAY_CACHE_KEY.json"
    if manifest_fp.is_symlink() or not manifest_fp.is_file():
        return None
    manifest = _read_json_safe(manifest_fp)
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

    out_resolved = out_dir.resolve()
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

    # Validate safe relative path + zero symlink components + strict containment BEFORE reading/hashing ANY file.
    for rel, exp_sha in recorded_hashes.items():
        rel_s = str(rel)
        if not _is_safe_cache_relpath(rel_s):
            return None
        if _has_symlink_component(out_dir, rel_s):
            return None
        fp = out_dir / rel_s
        if not fp.is_file():
            return None
        try:
            if not fp.resolve().is_relative_to(out_resolved):
                return None
        except OSError:
            return None
        if sha256_file(fp) != str(exp_sha):
            return None

    res_fp = out_dir / "replay" / "RESULT.json"
    if res_fp.is_symlink():
        return None
    res_doc = _read_json_safe(res_fp)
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


def seed_replay_cache_from_sibling(
    out_dir: Path,
    expected_key: str,
    *,
    expected_closeup_key: str | None = None,
    expected_final_review_key: str | None = None,
    sibling_dirs: Sequence[Path] = (),
) -> dict[str, Any] | None:
    """Seed ``out_dir`` from a SHA-256-verified sibling output dir matching ``expected_key``.

    Strict security invariants:
    - Rejects symlinked ``out_dir``, sibling dirs, ``REPLAY_CACHE_KEY.json``, or ANY source/dest path component.
    - Rejects ANY sibling whose ``file_hashes`` contains a non-allowlisted path (zero file smuggling of
      ``VERIFIER_CACHE.json``, ``WHOLE_HAND_CONTRACT.json``, or arbitrary paths).
    - Two-pass selection prefers a sibling whose ``closeup_cache_key`` matches ``expected_closeup_key``.
    - Copies ``blind_closeups/*`` ONLY when ``closeup_cache_key`` matches; copies ``replay/FINAL_REVIEW.json``
      ONLY when ``expected_final_review_key`` is explicitly passed and matches.
    - Purges ALL stale artifacts in ``out_dir`` (including ``blind_sheets/``, ``WHOLE_HAND_CONTRACT.json``,
      ``INDEPENDENT_VERIFIER_VERDICT.json``) before writing and re-verifies post-copy integrity.
    """
    if out_dir.is_symlink():
        return None
    out_resolved = out_dir.resolve()

    candidates: list[tuple[int, Path, dict[str, Any], bool, bool]] = []
    for raw_sib in sibling_dirs:
        sib = Path(raw_sib)
        if sib.is_symlink() or not sib.is_dir():
            continue
        try:
            sib_resolved = sib.resolve()
        except OSError:
            continue
        if sib_resolved == out_resolved:
            continue
        manifest = verify_replay_cache(
            sib_resolved,
            expected_key,
            expected_closeup_key=None,
            require_triptych=True,
            require_closeups=False,
        )
        if manifest is None:
            continue
        file_hashes = manifest.get("file_hashes")
        if not isinstance(file_hashes, Mapping) or not file_hashes:
            continue
        # Fail closed on ANY non-allowlisted entry in manifest['file_hashes'] (prevents smuggling).
        if any(_classify_allowed_seed_rel(str(rel)) is None for rel in file_hashes):
            continue
        cu_match = bool(
            expected_closeup_key is not None
            and str(manifest.get("closeup_cache_key") or "") == str(expected_closeup_key)
            and "blind_closeups/BLIND_CLOSEUP_MANIFEST.json" in file_hashes
        )
        fr_match = bool(
            expected_final_review_key is not None
            and str(manifest.get("final_review_cache_key") or "") == str(expected_final_review_key)
            and _FINAL_REVIEW_REL in file_hashes
        )
        priority = (0 if cu_match else 1) * 2 + (0 if fr_match else 1)
        candidates.append((priority, sib_resolved, manifest, cu_match, fr_match))

    candidates.sort(key=lambda item: (item[0], item[1].name))

    for _prio, sib_resolved, manifest, cu_match, fr_match in candidates:
        file_hashes = manifest.get("file_hashes") or {}
        valid_entries: list[tuple[str, Path, str]] = []
        ok = True
        for raw_rel, exp_sha in file_hashes.items():
            rel = str(raw_rel)
            kind = _classify_allowed_seed_rel(rel)
            if kind is None:
                ok = False
                break
            if kind == "closeup" and not cu_match:
                continue
            if kind == "final_review" and not fr_match:
                continue
            if _has_symlink_component(sib_resolved, rel):
                ok = False
                break
            src_fp = sib_resolved / rel
            if not src_fp.is_file():
                ok = False
                break
            try:
                if not src_fp.resolve().is_relative_to(sib_resolved):
                    ok = False
                    break
            except OSError:
                ok = False
                break
            valid_entries.append((rel, src_fp, str(exp_sha)))
        if not ok or not valid_entries:
            continue

        # Purge ALL stale replay/triptych/closeup/sheet/contract/verdict artifacts in out_dir before seeding.
        for sub in ("replay", "blind_closeups", "blind_sheets"):
            sub_p = out_resolved / sub
            if sub_p.is_symlink() or sub_p.is_file():
                sub_p.unlink()
            elif sub_p.is_dir():
                shutil.rmtree(sub_p)
        for stale_name in (
            "REVIEW_DEVIATION_REPORT.json",
            "REVIEW_TRIPTYCH_PREVIEW.png",
            "REVIEW_TRIPTYCH.mp4",
            "REPLAY_CACHE_KEY.json",
            "WHOLE_HAND_CONTRACT.json",
            "INDEPENDENT_VERIFIER_VERDICT.json",
        ):
            sp = out_resolved / stale_name
            if sp.is_symlink() or sp.is_file():
                sp.unlink()

        out_resolved.mkdir(parents=True, exist_ok=True)
        copied_hashes: dict[str, str] = {}
        copy_ok = True
        for rel, src_fp, exp_sha in valid_entries:
            if _has_symlink_component(out_resolved, rel):
                copy_ok = False
                break
            dst_fp = out_resolved / rel
            dst_fp.parent.mkdir(parents=True, exist_ok=True)
            if _has_symlink_component(out_resolved, rel):
                copy_ok = False
                break
            try:
                if not dst_fp.parent.resolve().is_relative_to(out_resolved):
                    copy_ok = False
                    break
            except OSError:
                copy_ok = False
                break
            shutil.copy2(src_fp, dst_fp)
            copied_hashes[rel] = exp_sha
        if not copy_ok:
            continue

        manifest_copy: dict[str, Any] = {
            "schema": "trajectory.replay_cache_manifest.v1",
            "replay_cache_key": str(expected_key),
            "created_at_utc": manifest.get("created_at_utc") or datetime.now(timezone.utc).isoformat(),
            "file_hashes": copied_hashes,
            "seeded_from_sibling": sib_resolved.name,
        }
        if cu_match and manifest.get("closeup_cache_key"):
            manifest_copy["closeup_cache_key"] = str(manifest["closeup_cache_key"])
        if fr_match and manifest.get("final_review_cache_key"):
            manifest_copy["final_review_cache_key"] = str(manifest["final_review_cache_key"])
        _atomic_write_json(out_resolved / "REPLAY_CACHE_KEY.json", manifest_copy)
        reverified = verify_replay_cache(
            out_resolved,
            expected_key,
            expected_closeup_key=expected_closeup_key if cu_match else None,
            expected_final_review_key=expected_final_review_key if fr_match else None,
            require_triptych=True,
            require_closeups=cu_match,
            require_final_review=fr_match,
        )
        if reverified is not None:
            return reverified
    return None


def _lookup_single_verifier_cache(cache_dir: Path, verifier_cache_key: str) -> dict[str, Any] | None:
    if cache_dir.is_symlink() or not cache_dir.is_dir():
        return None
    cache_fp = cache_dir / "VERIFIER_CACHE.json"
    if cache_fp.is_symlink() or not cache_fp.is_file():
        return None
    cache_doc = _read_json_safe(cache_fp)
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


def lookup_verifier_cache(
    out_dir: Path,
    verifier_cache_key: str,
    *,
    extra_cache_dirs: Sequence[Path] = (),
) -> dict[str, Any] | None:
    if out_dir.is_symlink():
        return None
    hit = _lookup_single_verifier_cache(out_dir, verifier_cache_key)
    if hit is not None:
        return hit
    out_resolved = out_dir.resolve()
    for raw_dir in extra_cache_dirs:
        cand = Path(raw_dir)
        if cand.is_symlink() or not cand.is_dir():
            continue
        try:
            if cand.resolve() == out_resolved:
                continue
        except OSError:
            continue
        sib_hit = _lookup_single_verifier_cache(cand, verifier_cache_key)
        if sib_hit is not None:
            sib_hit["cache_source_dir"] = cand.name
            return sib_hit
    return None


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
    "seed_replay_cache_from_sibling",
    "sha256_file",
    "verify_replay_cache",
    "write_replay_cache_manifest",
]
