"""Subprocess research/solve turn runner with full-provenance idempotent TRIALS.jsonl ledger and isolation."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from .isolation import preflight_isolation, scrub_environment
from .snapshot import ALLOWED_WORKBENCH_FILES

REPO_ROOT = Path(__file__).resolve().parents[2]
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_fs_token(raw: str) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(raw or "").strip()).strip("._-")
    return cleaned[:96] or "item"


def _canonical_digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree_content_digest(root: Path | None, *, reject_symlinks: bool = False) -> str:
    if root is None or not root.is_dir():
        return "missing"
    entries: list[tuple[str, str]] = []
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if p.is_symlink():
            if reject_symlinks:
                raise PermissionError(f"Symlink forbidden inside mounted tree {root}: {p}")
            continue
        if not p.is_file():
            continue
        entries.append((p.relative_to(root).as_posix(), _sha256_file(p)))
    return _canonical_digest(entries)


def _build_trusted_w0_workbench_baselines() -> dict[str, dict[str, str]]:
    """Hash all trusted immutable W0 ``workbench/*.py`` files (plus base_text for the 5 editable files)."""
    out: dict[str, dict[str, str]] = {}
    wb_dir = REPO_ROOT / "workbench"
    if not wb_dir.is_dir():
        return out
    for p in sorted(wb_dir.rglob("*.py")):
        if "__pycache__" in p.parts or p.is_symlink() or not p.is_file():
            continue
        rel_py = p.relative_to(REPO_ROOT).as_posix()
        raw = p.read_bytes()
        entry: dict[str, str] = {"sha256": hashlib.sha256(raw).hexdigest()}
        if rel_py in ALLOWED_WORKBENCH_FILES:
            entry["base_text"] = raw.decode("utf-8")
        out[rel_py] = entry
    return out


def _load_trials_index(trials_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    idx: dict[tuple[str, str], dict[str, Any]] = {}
    if not trials_path.is_file():
        return idx
    for line in trials_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = str(row.get("session_id") or "")
        cid = str(row.get("call_id") or "")
        if sid and cid:
            idx[(sid, cid)] = row
    return idx


def _append_trial(trials_path: Path, row: Mapping[str, Any]) -> None:
    trials_path.parent.mkdir(parents=True, exist_ok=True)
    with trials_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


# Explicit read-only source subpackages mounted inside Landlock (NEVER REPO_ROOT, .runs, .git, tests, or workbench).
_REPO_RO_SUBDIRS: tuple[str, ...] = (
    "core",
    "hardware",
    "harness",
    "library",
    "pass1",
    "scene_adapter",
    "verifier",
    "cli",
    "motor_memory",
)


_ASSET_REF_KEY_NAMES: frozenset[str] = frozenset({
    "scene",
    "scene_xml",
    "model_xml",
    "xml",
    "mjcf",
    "urdf",
    "twin_xml",
    "hand_xml",
    "mesh",
    "mesh_path",
    "meshes",
    "texture",
    "texture_path",
    "textures",
    "asset",
    "assets",
    "asset_path",
    "contract",
    "contract_path",
    "coupling_contract",
    "coupling_contract_path",
    "whole_hand_contract",
    "whole_hand_contract_path",
    "phase_contract",
    "phase_contract_path",
    "formal_reset",
    "compiled_model",
    "arrays",
    "reference",
    "reference_path",
    "config",
    "config_path",
    "source_asset_sha256",
    "embodiment",
    "embodiment_path",
    "sharpa_assets_root",
    "clip_dir",
    "clip_path",
    "camera_track",
    "camera_track_path",
    "video_path",
    "source_video",
    "rgb_video",
    "video",
})


def _is_broad_or_unsafe_ro_root(rp: Path, *, forbidden_roots: Sequence[Path] = ()) -> bool:
    rp_res = rp.resolve()
    broad: set[Path] = {REPO_ROOT, Path.cwd().resolve()}
    if rp_res.anchor:
        broad.add(Path(rp_res.anchor).resolve())
    try:
        broad.add(Path.home().resolve())
    except Exception:
        pass
    for tmp_cand in ("/tmp", "/var/tmp", tempfile.gettempdir()):
        try:
            broad.add(Path(tmp_cand).resolve())
        except Exception:
            pass
    if rp_res in broad:
        return True
    for fr in forbidden_roots:
        fr_res = fr.resolve()
        if rp_res == fr_res or fr_res.is_relative_to(rp_res):
            return True
    return False


def _sanitize_pythonpath_entries(
    raw_pythonpath: str | None,
    *,
    forbidden_roots: Sequence[Path],
) -> list[str]:
    entries: list[str] = [str(REPO_ROOT)]
    seen: set[str] = {str(REPO_ROOT)}
    if not raw_pythonpath:
        return entries
    for part in str(raw_pythonpath).split(os.pathsep):
        s = part.strip()
        if not s:
            continue
        p = Path(s)
        # Reject relative paths (e.g. '.', 'pass1') so writable cwd (scratch/) can NEVER enter sys.path!
        if not p.is_absolute():
            continue
        try:
            rp = p.resolve()
        except OSError:
            continue
        if not rp.exists() or not rp.is_dir():
            continue
        if _is_broad_or_unsafe_ro_root(rp, forbidden_roots=forbidden_roots):
            continue
        if any(rp.is_relative_to(fr.resolve()) for fr in forbidden_roots):
            continue
        rstr = str(rp)
        if rstr not in seen:
            seen.add(rstr)
            entries.append(rstr)
    return entries


def _collect_python_ro_roots(*, forbidden_roots: Sequence[Path] = ()) -> list[str]:
    roots: set[str] = set()
    py_home = Path(sys.executable).resolve().parent.parent
    if py_home.exists() and not _is_broad_or_unsafe_ro_root(py_home, forbidden_roots=forbidden_roots):
        roots.add(str(py_home))
    for sub in _REPO_RO_SUBDIRS:
        p = REPO_ROOT / sub
        if p.exists():
            roots.add(str(p.resolve()))
    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry)
        if not p.is_absolute() or not p.exists():
            continue
        rp = p.resolve()
        if _is_broad_or_unsafe_ro_root(rp, forbidden_roots=forbidden_roots):
            continue
        roots.add(str(rp))
    for attr in ("prefix", "base_prefix", "exec_prefix", "base_exec_prefix"):
        val = getattr(sys, attr, None)
        if val and Path(val).exists():
            rp = Path(val).resolve()
            if not _is_broad_or_unsafe_ro_root(rp, forbidden_roots=forbidden_roots):
                roots.add(str(rp))
    # Resolve symlinked packages inside site-packages (e.g. shared venv torch/mujoco symlinks) for Landlock RO access,
    # strictly enforcing the same REPO_ROOT/cwd/broad-root exclusion and NEVER upgrading single-file symlinks to .parent!
    for sp_raw in list(roots):
        sp = Path(sp_raw)
        if sp.name in ("site-packages", "dist-packages") and sp.is_dir():
            try:
                for child in sp.iterdir():
                    if child.is_symlink():
                        try:
                            tgt = child.resolve()
                            if not tgt.exists():
                                continue
                            if _is_broad_or_unsafe_ro_root(tgt, forbidden_roots=forbidden_roots):
                                continue
                            roots.add(str(tgt))
                        except OSError:
                            pass
            except OSError:
                pass
    # On Linux, include parent directories of mapped shared libraries (e.g. custom MuJoCo toolchain libc++.so.1)
    # so spawned parallel workers under Landlock can dlopen scientific extensions without loosening broad roots.
    maps_p = Path("/proc/self/maps")
    if maps_p.is_file():
        try:
            import mujoco  # noqa: F401
        except Exception:
            pass
        try:
            for ln in maps_p.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = ln.split()
                if len(parts) < 6 or not parts[5].startswith("/"):
                    continue
                so_p = Path(parts[5])
                if ".so" not in so_p.name or not so_p.exists():
                    continue
                cands = [so_p.parent]
                if so_p.parent.parent.name.startswith("llvm-") and so_p.parent.parent.parent.name == "lib":
                    cands.append(so_p.parent.parent.parent)
                for cand in cands:
                    try:
                        rp = cand.resolve()
                    except OSError:
                        continue
                    if str(rp).startswith(("/usr/", "/lib/", "/lib64/")) or rp in (Path("/usr"), Path("/lib"), Path("/lib64")):
                        continue
                    if _is_broad_or_unsafe_ro_root(rp, forbidden_roots=forbidden_roots):
                        continue
                    if any(rp.is_relative_to(fr.resolve()) for fr in forbidden_roots):
                        continue
                    if rp.is_relative_to(REPO_ROOT) or rp.is_relative_to(Path(tempfile.gettempdir()).resolve()):
                        continue
                    roots.add(str(rp))
        except OSError:
            pass
    return sorted(roots)


def _create_readonly_pkg_bridge(*, rw_roots: Sequence[str] = ()) -> Path:
    """Create a minimal read-only symlink bridge exposing ONLY `_REPO_RO_SUBDIRS` for Landlock child imports."""
    rw_resolved = [Path(r).resolve() for r in rw_roots if r]

    def _inside_rw(p: Path) -> bool:
        rp = p.resolve()
        return any(rp == rw or rp.is_relative_to(rw) or rw.is_relative_to(rp) for rw in rw_resolved)

    bridge_dir = Path(tempfile.mkdtemp(prefix="res_pkg_bridge_")).resolve()
    if _inside_rw(bridge_dir):
        shutil.rmtree(bridge_dir, ignore_errors=True)
        fallback_parent = Path("/tmp")
        if not fallback_parent.is_dir():
            raise PermissionError("Cannot create read-only pkg_bridge outside writable sandbox roots")
        bridge_dir = Path(tempfile.mkdtemp(prefix="res_pkg_bridge_", dir=str(fallback_parent))).resolve()
        if _inside_rw(bridge_dir):
            shutil.rmtree(bridge_dir, ignore_errors=True)
            raise PermissionError("Cannot create read-only pkg_bridge outside writable sandbox roots")
    for sub in _REPO_RO_SUBDIRS:
        src = REPO_ROOT / sub
        if src.is_dir() and not src.is_symlink():
            os.symlink(str(src.resolve()), str(bridge_dir / sub))
    return bridge_dir


def _assert_no_private_root_exposure(
    ro_roots: Sequence[str],
    rw_roots: Sequence[str],
    private_dir: Path | None,
) -> None:
    if private_dir is None:
        return
    priv = private_dir.resolve()
    for raw in (*ro_roots, *rw_roots):
        rp = Path(raw).resolve()
        if rp == priv or priv.is_relative_to(rp):
            raise PermissionError(f"Sandbox root {rp} illegally exposes private directory {priv}")


def _persist_turn_artifacts(
    art_dir: Path,
    *,
    code: str,
    result: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Save exact turn code, image blobs, and full receipt atomically for lossless replay & provenance."""
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "CODE.py").write_text(str(code), encoding="utf-8")

    img_refs: list[dict[str, Any]] = []
    imgs = result.get("images") or []
    if imgs:
        img_dir = art_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for idx, im in enumerate(imgs):
            b64 = str(im.get("data") or "")
            if not b64:
                continue
            mime = str(im.get("mimeType") or "image/jpeg")
            ext = ".png" if "png" in mime else ".jpg"
            raw_b = base64.b64decode(b64)
            sha = hashlib.sha256(raw_b).hexdigest()
            img_file = img_dir / f"img_{idx:02d}{ext}"
            img_file.write_bytes(raw_b)
            img_refs.append({
                "index": idx,
                "artifact_id": str(im.get("artifact_id") or f"img_{idx:02d}"),
                "mimeType": mime,
                "path": str(img_file),
                "sha256": sha,
                "bytes": len(raw_b),
                "times_s": list(im.get("times_s") or ()),
                "caption": str(im.get("caption") or ""),
            })

    res_no_b64 = {k: (img_refs if k == "images" else v) for k, v in result.items()}
    tmp_full = art_dir / ".RESULT_FULL.json.tmp"
    tmp_full.write_text(json.dumps(res_no_b64, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_full.replace(art_dir / "RESULT_FULL.json")
    return img_refs


def _restore_cached_result(trial_row: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct exact idempotent cached receipt INCLUDING original base64 images."""
    art_dir_raw = trial_row.get("artifacts_dir")
    if isinstance(art_dir_raw, str) and (Path(art_dir_raw) / "RESULT_FULL.json").is_file():
        res = json.loads((Path(art_dir_raw) / "RESULT_FULL.json").read_text(encoding="utf-8"))
        restored_imgs: list[dict[str, Any]] = []
        for im in res.get("images") or ():
            p = Path(str(im.get("path") or ""))
            if not p.is_file():
                raise FileNotFoundError(f"Cached image missing for idempotent replay: {p}")
            raw_b = p.read_bytes()
            if im.get("sha256") and hashlib.sha256(raw_b).hexdigest() != im["sha256"]:
                raise RuntimeError(f"Cached image digest mismatch: {p}")
            restored_imgs.append({
                "artifact_id": im.get("artifact_id"),
                "mimeType": im.get("mimeType") or "image/jpeg",
                "data": base64.b64encode(raw_b).decode("ascii"),
                "sha256": im.get("sha256"),
                "times_s": list(im.get("times_s") or ()),
                "caption": im.get("caption") or "",
            })
        res["images"] = restored_imgs
        res["cached_replay"] = True
        if "runner_stage_timing" not in res and isinstance(trial_row.get("runner_stage_timing"), Mapping):
            res["runner_stage_timing"] = dict(trial_row["runner_stage_timing"])
        return res
    res = dict(trial_row["result"])
    res["cached_replay"] = True
    if "runner_stage_timing" not in res and isinstance(trial_row.get("runner_stage_timing"), Mapping):
        res["runner_stage_timing"] = dict(trial_row["runner_stage_timing"])
    return res


def run_session_turn(
    *,
    trials_path: str | Path,
    session_id: str,
    call_id: str,
    mode: str,
    code: str,
    workbench_root: str | Path,
    allowed_cases: Mapping[str, Mapping[str, Any]],
    desk_dir: str | Path,
    scratch_dir: str | Path,
    ext_bundle_dir: str | Path | None = None,
    history_dir: str | Path | None = None,
    feedback_dir: str | Path | None = None,
    corpus_dir: str | Path | None = None,
    source_dir: str | Path | None = None,
    worktree_dir: str | Path | None = None,
    parent_version: str = "",
    reservation_id: str | None = None,
    max_candidates: int = 16,
    max_controlled_steps: int = 6000,
    max_images_per_turn: int = 8,
    wall_timeout_s: int = 180,
    cpu_timeout_s: int = 120,
    fsize_limit_bytes: int = 512 * 1024 * 1024,
    native_workers: int = 1,
    require_landlock: bool = True,
    extra_ro_roots: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Execute one isolated Python turn with full-input idempotency, Landlock enforcement, and provenance logging."""
    if mode not in ("research", "solve"):
        raise ValueError(f"mode must be 'research' or 'solve', got {mode!r}")
    if mode == "solve" and corpus_dir is not None:
        raise PermissionError("corpus_dir is strictly forbidden in solve mode (research-only physical corpus)")
    eff_corpus_dir: Path | None = None
    if mode == "research" and corpus_dir is not None:
        raw_corpus = Path(corpus_dir)
        if raw_corpus.is_symlink():
            raise PermissionError(f"Symlink forbidden for corpus_dir: {raw_corpus}")
        eff_corpus_dir = raw_corpus.resolve()
        if not eff_corpus_dir.is_dir():
            raise FileNotFoundError(f"corpus_dir not found: {eff_corpus_dir}")
    for bname, bval in (
        ("max_candidates", max_candidates),
        ("max_controlled_steps", max_controlled_steps),
        ("wall_timeout_s", wall_timeout_s),
        ("cpu_timeout_s", cpu_timeout_s),
        ("max_images_per_turn", max_images_per_turn),
        ("fsize_limit_bytes", fsize_limit_bytes),
        ("native_workers", native_workers),
    ):
        if isinstance(bval, bool) or not isinstance(bval, int) or bval < 0:
            raise ValueError(f"Budget parameter {bname} must be a non-negative integer, got {bval!r}")
    if native_workers < 1:
        raise ValueError(f"Budget parameter native_workers must be >= 1, got {native_workers!r}")

    from workbench.timing import StageTimer

    runner_timer = StageTimer(
        expected_stages=("preflight_and_hash_s", "subprocess_wall_s", "persist_and_ledger_s"),
    )
    preflight_t0 = time.perf_counter()
    wb_p = Path(workbench_root).resolve()
    desk_p = Path(desk_dir).resolve()
    scratch_p = Path(scratch_dir).resolve()
    desk_p.mkdir(parents=True, exist_ok=True)
    scratch_p.mkdir(parents=True, exist_ok=True)

    # Full authoritative input binding (code, workbench tree, parent version, case digests, run budget, desk/history/source digests, reservation)
    cases_binding: dict[str, Any] = {}
    for cid in sorted(allowed_cases.keys()):
        cs = allowed_cases[cid]
        pub_j = cs.get("public_case_json")
        pub_sha = _sha256_file(Path(pub_j)) if (pub_j and Path(pub_j).is_file()) else "missing"
        ev_p = cs.get("evaluation_contract_path")
        ev_sha = cs.get("evaluation_contract_sha256")
        if ev_p and Path(ev_p).is_file():
            ev_sha = _sha256_file(Path(ev_p))
        cases_binding[cid] = (
            {"public_case_sha256": pub_sha, "evaluation_contract_sha256": ev_sha}
            if ev_sha
            else pub_sha
        )

    tpath = Path(trials_path).resolve()
    sid_slug = f"{_safe_fs_token(session_id)}_{hashlib.sha256(str(session_id).encode('utf-8')).hexdigest()[:8]}"
    cid_slug = f"{_safe_fs_token(call_id)}_{hashlib.sha256(str(call_id).encode('utf-8')).hexdigest()[:8]}"
    art_dir = tpath.parent / "trial_artifacts" / sid_slug / cid_slug
    in_flight_marker = art_dir / "IN_FLIGHT.json"

    eff_ext_bundle_dir: Path | None = None
    if ext_bundle_dir is not None and str(ext_bundle_dir).strip():
        raw_ext_b = Path(ext_bundle_dir)
        if raw_ext_b.is_symlink():
            raise PermissionError(f"Symlink forbidden for ext_bundle_dir: {raw_ext_b}")
        eff_ext_bundle_dir = raw_ext_b.resolve()
        if not eff_ext_bundle_dir.is_dir():
            raise FileNotFoundError(f"ext_bundle_dir not found: {eff_ext_bundle_dir}")

    wb_tree_digest = _tree_content_digest(wb_p)
    pre_desk_digest = _tree_content_digest(desk_p)
    ext_bundle_digest = _tree_content_digest(eff_ext_bundle_dir, reject_symlinks=True) if eff_ext_bundle_dir else "none"
    eff_feedback_dir = Path(feedback_dir).resolve() if (mode == "research" and feedback_dir is not None) else None
    history_digest = _tree_content_digest(Path(history_dir).resolve()) if history_dir else "none"
    feedback_digest = _tree_content_digest(eff_feedback_dir) if eff_feedback_dir else "none"
    corpus_digest = _tree_content_digest(eff_corpus_dir, reject_symlinks=True) if eff_corpus_dir else "none"
    source_digest = _tree_content_digest(Path(source_dir).resolve()) if source_dir else "none"
    base_digest_payload = {
        "mode": mode,
        "code": code,
        "workbench_root": str(wb_p),
        "desk_dir": str(desk_p),
        "ext_bundle_tree_digest": ext_bundle_digest,
        "history_tree_digest": history_digest,
        "feedback_tree_digest": feedback_digest,
        "corpus_tree_digest": corpus_digest,
        "source_tree_digest": source_digest,
        "parent_version": str(parent_version or ""),
        "allowed_cases": cases_binding,
        "run_config": {
            "max_candidates": int(max_candidates),
            "max_controlled_steps": int(max_controlled_steps),
            "max_images_per_turn": int(max_images_per_turn),
            "wall_timeout_s": int(wall_timeout_s),
            "cpu_timeout_s": int(cpu_timeout_s),
            "fsize_limit_bytes": int(fsize_limit_bytes),
            "native_workers": int(native_workers),
        },
        "reservation_id": str(reservation_id or ""),
    }
    input_digest = _canonical_digest({
        **base_digest_payload,
        "workbench_tree_digest": wb_tree_digest,
        "pre_desk_tree_digest": pre_desk_digest,
    })

    existing = _load_trials_index(tpath).get((str(session_id), str(call_id)))
    if existing is not None:
        if in_flight_marker.is_file():
            raise RuntimeError(f"Incomplete in-flight execution marker exists for ({session_id!r}, {call_id!r}); reconcile before retry")
        ex_base = str(existing.get("base_input_digest") or "")
        cur_base = _canonical_digest(base_digest_payload)
        wb_matches = wb_tree_digest in (
            str(existing.get("pre_workbench_tree_digest") or ""),
            str(existing.get("post_workbench_tree_digest") or ""),
        )
        desk_matches = pre_desk_digest in (
            str(existing.get("pre_desk_tree_digest") or ""),
            str(existing.get("post_desk_tree_digest") or ""),
        )
        if not (ex_base == cur_base and wb_matches and desk_matches):
            raise ValueError(
                f"Idempotency conflict for ({session_id!r}, {call_id!r}): request/budget/desk/version digest mismatch"
            )
        return _restore_cached_result(existing)

    if in_flight_marker.is_file():
        raise RuntimeError(
            f"Incomplete partial execution detected at {in_flight_marker} without committed TRIALS receipt; reconcile before retrying"
        )

    iso_info = preflight_isolation()
    enforce_landlock = bool(iso_info["landlock_available"])
    if require_landlock and not enforce_landlock:
        raise PermissionError(
            f"Linux Landlock required for untrusted execution, unavailable on platform={iso_info['platform']!r}"
        )

    lab_private_roots: list[Path] = []
    for cand_parent in (tpath.parent, tpath.parent.parent, tpath.parent.parent.parent):
        cand_priv = cand_parent / "private"
        if cand_priv.is_dir():
            cand_res = cand_priv.resolve()
            if cand_res not in lab_private_roots:
                lab_private_roots.append(cand_res)
    forbidden_ro_roots: list[Path] = [scratch_p, desk_p]
    if worktree_dir is not None:
        forbidden_ro_roots.append(Path(worktree_dir).resolve())
    forbidden_ro_roots.extend(lab_private_roots)

    read_roots: dict[str, str] = {"desk": str(desk_p), "scratch": str(scratch_p)}
    write_roots: dict[str, str] = {"desk": str(desk_p), "scratch": str(scratch_p)}
    ro_roots: list[str] = _collect_python_ro_roots(forbidden_roots=forbidden_ro_roots) + [str(wb_p)]
    rw_roots: list[str] = [str(desk_p), str(scratch_p)]

    if source_dir is not None and Path(source_dir).exists():
        s_p = Path(source_dir).resolve()
        read_roots["source"] = str(s_p)
        ro_roots.append(str(s_p))
    if history_dir is not None and Path(history_dir).exists():
        h_p = Path(history_dir).resolve()
        read_roots["history"] = str(h_p)
        ro_roots.append(str(h_p))
    if eff_feedback_dir is not None and eff_feedback_dir.exists():
        read_roots["feedback"] = str(eff_feedback_dir)
        ro_roots.append(str(eff_feedback_dir))
    if eff_corpus_dir is not None and eff_corpus_dir.exists():
        read_roots["corpus"] = str(eff_corpus_dir)
        ro_roots.append(str(eff_corpus_dir))
    if eff_ext_bundle_dir is not None and eff_ext_bundle_dir.exists():
        ro_roots.append(str(eff_ext_bundle_dir))
    if worktree_dir is not None and Path(worktree_dir).exists():
        wt_p = Path(worktree_dir).resolve()
        read_roots["worktree"] = str(wt_p)
        if mode == "research":
            write_roots["worktree"] = str(wt_p)
            rw_roots.append(str(wt_p))
        else:
            ro_roots.append(str(wt_p))

    # Authorize ONLY the exact read-only paths of the granted cases (never parent private/ or broad roots!)
    from .eval_contract import verify_evaluation_contract_file

    for cid, cspec in allowed_cases.items():
        for k in ("public_case_json", "clip_path", "config_path", "reference_path", "observer_path", "evaluation_contract_path"):
            val = cspec.get(k)
            if not val:
                continue
            raw_p = Path(val)
            if k == "evaluation_contract_path":
                # Fail closed against file & parent-dir symlinks, cross-case poisoning, and arbitrary mounts (R2-P0-1)!
                for _chk in (raw_p, raw_p.parent, raw_p.parent.parent):
                    if _chk != _chk.parent and _chk.is_symlink():
                        raise PermissionError(
                            f"Symlink forbidden in evaluation_contract_path ancestry for case {cid!r}: {_chk}"
                        )
                p = raw_p.resolve()
                matched_priv = next((pr for pr in lab_private_roots if p.is_relative_to(pr)), None)
                if matched_priv is not None:
                    allowed_case_priv_dir = (matched_priv / "cases" / str(cid)).resolve()
                    expected_case_contract = allowed_case_priv_dir / "EVALUATION_CONTRACT.json"
                    if p != expected_case_contract:
                        raise PermissionError(
                            f"Unauthorized evaluation_contract_path inside private/ for case {cid!r}: "
                            f"{p} != {expected_case_contract}"
                        )
                    verify_evaluation_contract_file(
                        raw_p,
                        expected_sha256=cspec.get("evaluation_contract_sha256"),
                        expected_canonical_sha256=cspec.get("evaluation_contract_canonical_sha256"),
                        allowed_root=allowed_case_priv_dir,
                    )
                    ro_roots.append(str(p))
                else:
                    # Outside private/, ONLY allow the exact observer-sibling evaluation.json of this case!
                    obs_raw = cspec.get("observer_path")
                    if not obs_raw:
                        raise PermissionError(
                            f"Unauthorized external evaluation_contract_path without observer_path for case {cid!r}: {p}"
                        )
                    expected_sib = (Path(str(obs_raw)).resolve().parent / "evaluation.json").resolve()
                    if p != expected_sib:
                        raise PermissionError(
                            f"Unauthorized external evaluation_contract_path for case {cid!r}: "
                            f"{p} != observer sibling {expected_sib}"
                        )
                    if _is_broad_or_unsafe_ro_root(p, forbidden_roots=forbidden_ro_roots):
                        raise PermissionError(
                            f"Refusing unsafe Landlock ro_root for evaluation_contract_path of case {cid!r}: {p}"
                        )
                    verify_evaluation_contract_file(
                        raw_p,
                        expected_sha256=cspec.get("evaluation_contract_sha256"),
                        expected_canonical_sha256=cspec.get("evaluation_contract_canonical_sha256"),
                        allowed_root=expected_sib.parent,
                    )
                    ro_roots.append(str(p))
                continue
            p = raw_p.resolve()
            if k == "public_case_json":
                cand_ro = p.parent
            elif k in ("config_path", "reference_path", "observer_path"):
                cand_ro = p if p.is_dir() else p.parent
            else:
                cand_ro = p
            if not _is_broad_or_unsafe_ro_root(cand_ro, forbidden_roots=forbidden_ro_roots):
                ro_roots.append(str(cand_ro))
        cfg_val = cspec.get("config_path")
        if cfg_val and Path(cfg_val).is_file():
            try:
                cfg_p = Path(cfg_val).resolve()
                cfg_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
                seen_ro_entries: set[str] = set()
                referenced_jsons: list[Path] = []

                def _record_ro_asset_path(raw_ref: Any, base_dir: Path, *, allow_dir_for_xml: bool = True) -> Path | None:
                    if not isinstance(raw_ref, str) or not raw_ref.strip():
                        return None
                    s_ref = raw_ref.strip()
                    cand = Path(s_ref)
                    full = cand.resolve() if cand.is_absolute() else (base_dir / cand).resolve()
                    if not full.exists():
                        return None
                    # Pass exact file paths to Landlock; only upgrade XML/MJCF/URDF scene files to .parent so
                    # MuJoCo can load sibling relative meshes/textures, and NEVER allow broad/unsafe roots.
                    if full.is_dir():
                        target_ro = full
                    elif allow_dir_for_xml and full.suffix.lower() in (".xml", ".mjcf", ".urdf"):
                        target_ro = full.parent
                    else:
                        target_ro = full
                    if _is_broad_or_unsafe_ro_root(target_ro, forbidden_roots=forbidden_ro_roots):
                        return None
                    r_str = str(target_ro)
                    if r_str not in seen_ro_entries:
                        seen_ro_entries.add(r_str)
                        ro_roots.append(r_str)
                    return full

                def _walk_ro_asset_refs(obj: Any, base_dir: Path, *, collect_sub_jsons: bool = False, in_asset_map: bool = False) -> None:
                    if isinstance(obj, Mapping):
                        for k_str, val_item in obj.items():
                            kl = str(k_str).lower() if isinstance(k_str, str) else ""
                            is_asset_key = kl in _ASSET_REF_KEY_NAMES or kl.endswith(("_xml", "_path", "_contract", "_mesh", "_texture"))
                            if in_asset_map and isinstance(k_str, str) and (
                                k_str.startswith("/") or k_str.endswith((".obj", ".stl", ".png", ".jpg", ".xml", ".mjcf"))
                            ):
                                _record_ro_asset_path(k_str, base_dir, allow_dir_for_xml=True)
                            if isinstance(val_item, str):
                                if is_asset_key or in_asset_map:
                                    hit = _record_ro_asset_path(val_item, base_dir, allow_dir_for_xml=True)
                                    if collect_sub_jsons and hit is not None and hit.is_file() and hit.suffix.lower() == ".json":
                                        referenced_jsons.append(hit)
                            elif isinstance(val_item, Mapping):
                                # Support canonical {"path": "...", "sha256": "..."} asset/contract/reset ref dicts
                                ref_path_val = val_item.get("path")
                                has_sha_ref = isinstance(ref_path_val, str) and isinstance(val_item.get("sha256"), str) and len(str(val_item.get("sha256"))) == 64
                                if isinstance(ref_path_val, str) and (is_asset_key or in_asset_map or has_sha_ref):
                                    hit = _record_ro_asset_path(ref_path_val, base_dir, allow_dir_for_xml=True)
                                    if collect_sub_jsons and hit is not None and hit.is_file() and hit.suffix.lower() == ".json":
                                        referenced_jsons.append(hit)
                                next_in_map = in_asset_map or kl in ("source_asset_sha256", "model", "assets", "meshes", "textures", "contracts")
                                _walk_ro_asset_refs(val_item, base_dir, collect_sub_jsons=collect_sub_jsons, in_asset_map=next_in_map)
                            elif isinstance(val_item, list):
                                next_in_map = in_asset_map or kl in ("source_asset_sha256", "model", "assets", "meshes", "textures", "contracts")
                                _walk_ro_asset_refs(val_item, base_dir, collect_sub_jsons=collect_sub_jsons, in_asset_map=next_in_map)
                    elif isinstance(obj, list):
                        for item in obj:
                            if isinstance(item, str) and in_asset_map:
                                _record_ro_asset_path(item, base_dir, allow_dir_for_xml=True)
                            elif isinstance(item, (Mapping, list)):
                                _walk_ro_asset_refs(item, base_dir, collect_sub_jsons=collect_sub_jsons, in_asset_map=in_asset_map)

                _walk_ro_asset_refs(cfg_doc, cfg_p.parent, collect_sub_jsons=True)
                # Follow 1 level of referenced scene contract JSONs (e.g. COUPLING_CONTRACT.json -> WHOLE_HAND_CONTRACT.json)
                for sub_jp in referenced_jsons[:16]:
                    try:
                        if sub_jp.stat().st_size <= 2 * 1024 * 1024:
                            _walk_ro_asset_refs(json.loads(sub_jp.read_text(encoding="utf-8")), sub_jp.parent, collect_sub_jsons=False)
                    except Exception:
                        pass
            except Exception:
                pass
        clip_val = cspec.get("clip_path")
        if clip_val and Path(clip_val).is_dir():
            from .cases import resolve_clip_camera_track_files, resolve_clip_video_path

            clip_dir_res = Path(clip_val).resolve()
            vfull = resolve_clip_video_path(clip_dir_res, cfg_val)
            if vfull is not None and vfull.is_file() and not _is_broad_or_unsafe_ro_root(vfull, forbidden_roots=forbidden_ro_roots):
                # Grant Landlock access to the exact resolved video file ONLY, never its parent directory!
                ro_roots.append(str(vfull))
            for cam_f in resolve_clip_camera_track_files(clip_dir_res, cfg_val):
                if cam_f.is_file() and not _is_broad_or_unsafe_ro_root(cam_f, forbidden_roots=forbidden_ro_roots):
                    ro_roots.append(str(cam_f))
    try:
        import core  # noqa: F401
        from library.review_triptych import _find_ffmpeg_exe

        ff_bin = _find_ffmpeg_exe()
        if ff_bin:
            ff_p = Path(ff_bin).resolve()
            if ff_p.is_file() and not _is_broad_or_unsafe_ro_root(ff_p, forbidden_roots=forbidden_ro_roots):
                ro_roots.append(str(ff_p))
    except Exception:
        pass
    for extra in extra_ro_roots:
        if extra and Path(extra).exists():
            er = Path(extra).resolve()
            if not _is_broad_or_unsafe_ro_root(er, forbidden_roots=forbidden_ro_roots):
                ro_roots.append(str(er))

    clean_pypaths = _sanitize_pythonpath_entries(os.environ.get("PYTHONPATH"), forbidden_roots=forbidden_ro_roots)
    for p_entry in clean_pypaths:
        if p_entry != str(REPO_ROOT):
            ro_roots.append(p_entry)

    worker_pypaths = list(clean_pypaths)
    with contextlib.ExitStack() as _turn_cleanup_stack:
        if enforce_landlock:
            # Expose ONLY _REPO_RO_SUBDIRS via a read-only symlink bridge so spawn children can import
            # harness/core/pass1 under Landlock without ever granting READ_DIR on REPO_ROOT!
            # Keep REPO_ROOT strictly at the tail of PYTHONPATH ONLY for pre-Landlock bootstrap of trusted W0
            # workbench.sandbox/timing (stripped from sys.path & PYTHONPATH by _worker.py before spawning children).
            pkg_bridge_dir = _create_readonly_pkg_bridge(rw_roots=rw_roots)
            _turn_cleanup_stack.callback(shutil.rmtree, pkg_bridge_dir, True)
            ro_roots.append(str(pkg_bridge_dir))
            mapped_pypaths: list[str] = [str(pkg_bridge_dir)]
            if (pkg_bridge_dir / "pass1").is_dir():
                mapped_pypaths.append(str(pkg_bridge_dir / "pass1"))
            for p_entry in clean_pypaths:
                if p_entry in (str(REPO_ROOT), str(REPO_ROOT / "pass1")):
                    continue
                if p_entry not in mapped_pypaths:
                    mapped_pypaths.append(p_entry)
            mapped_pypaths.append(str(REPO_ROOT))
            worker_pypaths = mapped_pypaths
        # Guard against accidental private/ exposure via any ro_root or rw_root
        for _pr in lab_private_roots:
            _assert_no_private_root_exposure(ro_roots, rw_roots, _pr)

        worker_req = {
            "mode": mode,
            "code": code,
            "workbench_root": str(wb_p),
            "trusted_w0_workbench": _build_trusted_w0_workbench_baselines(),
            "allowed_cases": dict(allowed_cases),
            "scratch_dir": str(scratch_p),
            "ext_bundle_dir": str(eff_ext_bundle_dir) if eff_ext_bundle_dir is not None else None,
            "read_roots": read_roots,
            "write_roots": write_roots,
            "ro_roots": sorted(set(ro_roots)),
            "rw_roots": sorted(set(rw_roots)),
            "enforce_landlock": enforce_landlock,
            "max_candidates": int(max_candidates),
            "max_controlled_steps": int(max_controlled_steps),
            "max_images_per_turn": int(max_images_per_turn),
            "cpu_timeout_s": int(cpu_timeout_s),
            "fsize_limit_bytes": int(fsize_limit_bytes),
            "native_workers": int(native_workers),
        }

        art_dir.mkdir(parents=True, exist_ok=True)
        in_flight_marker.write_text(
            json.dumps({"session_id": session_id, "call_id": call_id, "input_digest": input_digest, "started_s": time.time()}) + "\n",
            encoding="utf-8",
        )

        worker_env_extra: dict[str, str] = {
            "PYTHONPATH": os.pathsep.join(worker_pypaths),
            "PYTHONSAFEPATH": "1",
            "TMPDIR": str(scratch_p),
        }
        default_gl = "cgl" if sys.platform == "darwin" else "egl"
        gl_val = os.environ.get("MUJOCO_GL") or default_gl
        worker_env_extra["MUJOCO_GL"] = gl_val
        if os.environ.get("PYOPENGL_PLATFORM"):
            worker_env_extra["PYOPENGL_PLATFORM"] = os.environ["PYOPENGL_PLATFORM"]
        elif gl_val in ("egl", "osmesa"):
            worker_env_extra["PYOPENGL_PLATFORM"] = gl_val
        env = scrub_environment(worker_env_extra)
        runner_timer.record_stage("preflight_and_hash_s", max(0.0, time.perf_counter() - preflight_t0))
        t0 = time.perf_counter()
        def _kill_process_group(p: subprocess.Popen[bytes]) -> None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                try:
                    p.kill()
                except Exception:
                    pass
            try:
                p.communicate(timeout=10)
            except Exception:
                try:
                    p.wait(timeout=5)
                except Exception:
                    pass

        def _read_meter_sidecar(fh: Any) -> dict[str, Any]:
            """Parse append-only JSONL meter sidecar and return the LAST complete valid JSON object (P1-4)."""
            try:
                fh.seek(0)
                raw = fh.read().decode("utf-8", errors="replace")
                last_doc: dict[str, Any] = {}
                for ln in raw.splitlines():
                    s = ln.strip()
                    if not s:
                        continue
                    try:
                        parsed = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, Mapping):
                        last_doc = dict(parsed)
                return last_doc
            except Exception:
                return {}

        with runner_timer.stage("subprocess_wall_s"):
            with tempfile.TemporaryFile(mode="w+b") as res_tmp, tempfile.TemporaryFile(mode="w+b") as meter_tmp:
                w_fd = res_tmp.fileno()
                m_fd = meter_tmp.fileno()
                os.set_inheritable(w_fd, True)
                os.set_inheritable(m_fd, True)
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-P",
                        "-B",
                        "-m",
                        "harness.research._worker",
                        "--result-fd",
                        str(w_fd),
                        "--meter-fd",
                        str(m_fd),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=str(scratch_p),
                    env=env,
                    pass_fds=(w_fd, m_fd),
                    start_new_session=True,
                )
                try:
                    try:
                        _, stderr_b = proc.communicate(
                            input=json.dumps(worker_req, ensure_ascii=False).encode("utf-8"),
                            timeout=max(5, int(wall_timeout_s)),
                        )
                        res_tmp.seek(0)
                        result_raw = res_tmp.read().decode("utf-8", errors="replace").strip()
                        if proc.returncode != 0 or not result_raw:
                            _kill_process_group(proc)
                            meter_doc = _read_meter_sidecar(meter_tmp)
                            res: dict[str, Any] = {
                                "status": "worker_error",
                                "error": (stderr_b.decode("utf-8", errors="replace") or f"Worker exited with code {proc.returncode}")[-4000:],
                                "stdout": "",
                                "wall_s": round(time.perf_counter() - t0, 4),
                                "cpu_s": None,
                                "eval_cpu_s": meter_doc.get("eval_cpu_s") if not meter_doc.get("reserved_in_flight") else None,
                                "private_cpu_s": None,
                                "controlled_candidates": int(meter_doc.get("controlled_candidates") or 0),
                                "controlled_steps": int(meter_doc.get("controlled_steps") or 0),
                                "dedup_skipped_candidates": int(meter_doc.get("dedup_skipped_candidates") or 0),
                                "early_stopped_saved_steps": int(meter_doc.get("early_stopped_saved_steps") or 0),
                                "budget_accounting_incomplete": True,
                                "submission": None,
                                "images": [],
                                "total_available_images": 0,
                                "dropped_image_count": 0,
                            }
                        else:
                            try:
                                res = json.loads(result_raw)
                            except json.JSONDecodeError as exc:
                                _kill_process_group(proc)
                                meter_doc = _read_meter_sidecar(meter_tmp)
                                res = {
                                    "status": "worker_error",
                                    "error": f"Worker emitted malformed JSON result ({exc}): {result_raw[-1000:]}",
                                    "stdout": "",
                                    "wall_s": round(time.perf_counter() - t0, 4),
                                    "cpu_s": None,
                                    "eval_cpu_s": meter_doc.get("eval_cpu_s") if not meter_doc.get("reserved_in_flight") else None,
                                    "private_cpu_s": None,
                                    "controlled_candidates": int(meter_doc.get("controlled_candidates") or 0),
                                    "controlled_steps": int(meter_doc.get("controlled_steps") or 0),
                                    "dedup_skipped_candidates": int(meter_doc.get("dedup_skipped_candidates") or 0),
                                    "early_stopped_saved_steps": int(meter_doc.get("early_stopped_saved_steps") or 0),
                                    "budget_accounting_incomplete": True,
                                    "submission": None,
                                    "images": [],
                                    "total_available_images": 0,
                                    "dropped_image_count": 0,
                                }
                    except subprocess.TimeoutExpired:
                        _kill_process_group(proc)
                        meter_doc = _read_meter_sidecar(meter_tmp)
                        res = {
                            "status": "timeout",
                            "error": f"Worker wall timeout exceeded ({wall_timeout_s}s)",
                            "stdout": "",
                            "wall_s": round(time.perf_counter() - t0, 4),
                            "cpu_s": None,
                            "eval_cpu_s": meter_doc.get("eval_cpu_s") if not meter_doc.get("reserved_in_flight") else None,
                            "private_cpu_s": None,
                            "controlled_candidates": int(meter_doc.get("controlled_candidates") or 0),
                            "controlled_steps": int(meter_doc.get("controlled_steps") or 0),
                            "dedup_skipped_candidates": int(meter_doc.get("dedup_skipped_candidates") or 0),
                            "early_stopped_saved_steps": int(meter_doc.get("early_stopped_saved_steps") or 0),
                            "budget_accounting_incomplete": True,
                            "submission": None,
                            "images": [],
                            "total_available_images": 0,
                            "dropped_image_count": 0,
                        }
                finally:
                    # Unconditionally reap process group so zero orphan worker children survive even if parent died early (P2-1)
                    _kill_process_group(proc)

    # Persist full code + image bytes + RESULT_FULL.json BEFORE committing TRIALS.jsonl and clearing IN_FLIGHT!
    def _collect_py_file_sha256s(wb_root_p: Path, desk_root_p: Path | None) -> dict[str, str]:
        out_hashes: dict[str, str] = {}
        wb_sub = wb_root_p / "workbench"
        if wb_sub.is_dir() and not wb_sub.is_symlink():
            for fp in sorted(wb_sub.rglob("*.py")):
                if "__pycache__" in fp.parts or fp.is_symlink() or not fp.is_file():
                    continue
                rel = fp.relative_to(wb_root_p).as_posix()
                out_hashes[f"W1/{rel}"] = hashlib.sha256(fp.read_bytes()).hexdigest()
        if desk_root_p is not None and desk_root_p.is_dir() and not desk_root_p.is_symlink():
            for fp in sorted(desk_root_p.rglob("*.py")):
                if "__pycache__" in fp.parts or fp.is_symlink() or not fp.is_file():
                    continue
                rel = fp.relative_to(desk_root_p).as_posix()
                out_hashes[f"A1/{rel}"] = hashlib.sha256(fp.read_bytes()).hexdigest()
        return out_hashes

    with runner_timer.stage("persist_and_ledger_s"):
        img_refs = _persist_turn_artifacts(art_dir, code=code, result=res)
        post_wb_digest = _tree_content_digest(wb_p)
        post_desk_digest = _tree_content_digest(desk_p)
        post_code_file_sha256s = _collect_py_file_sha256s(wb_p, desk_p)
        res_for_log = {k: (img_refs if k == "images" else v) for k, v in res.items()}
    if isinstance(res.get("stage_timing"), Mapping):
        runner_timer.set_child("worker", dict(res["stage_timing"]))
    runner_timer.set_cpu("worker_cpu_s", res.get("cpu_s") if isinstance(res.get("cpu_s"), (int, float)) else None)
    runner_timer.set_meta(
        call_type=f"runner_{mode}",
        session_id=str(session_id),
        call_id=str(call_id),
        parent_version=str(parent_version or ""),
        enforce_landlock=bool(enforce_landlock),
        cold_start=True,
        status=str(res.get("status") or "unknown"),
        timed_out=bool(res.get("status") == "timeout"),
        worker_error=bool(res.get("status") == "worker_error"),
    )
    runner_stage_timing = runner_timer.finish()
    trial_row = {
        "schema": "trajectory.research_trial.v2",
        "timestamp_s": round(time.time(), 3),
        "session_id": str(session_id),
        "call_id": str(call_id),
        "mode": mode,
        "parent_version": str(parent_version or ""),
        "reservation_id": str(reservation_id or ""),
        "input_digest": input_digest,
        "base_input_digest": _canonical_digest(base_digest_payload),
        "pre_workbench_tree_digest": wb_tree_digest,
        "post_workbench_tree_digest": post_wb_digest,
        "pre_desk_tree_digest": pre_desk_digest,
        "post_desk_tree_digest": post_desk_digest,
        "post_code_file_sha256s": post_code_file_sha256s,
        "code_sha256": hashlib.sha256(str(code).encode("utf-8")).hexdigest(),
        "artifacts_dir": str(art_dir),
        "workbench_root": str(wb_p),
        "allowed_cases": sorted(allowed_cases.keys()),
        "enforce_landlock": enforce_landlock,
        "runner_stage_timing": runner_stage_timing,
        "result": res_for_log,
    }
    _append_trial(tpath, trial_row)
    if in_flight_marker.is_file():
        in_flight_marker.unlink()
    res["cached_replay"] = False
    res["artifacts_dir"] = str(art_dir)
    res["runner_stage_timing"] = runner_stage_timing
    return res


__all__ = ["run_session_turn"]
