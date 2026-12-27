"""Authoritative Harness DomainTools runtime owning ledger, goal state, budget, and 4-tool dispatch."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import core  # noqa: F401
from trajectory_protocol.bindings import canonical
from trajectory_protocol.errors import ProtocolError, require
from trajectory_protocol.validation import strict_loads, validate

from . import goal as wg
from .daemon import DomainDaemon
from .execution_ops import (
    COMPACT_COMMIT_RECEIPT_MAX_BYTES,
    execute_commit,
    execute_finish,
    execute_rewind,
    resolve_candidate_for_commit,
)
from .ledger import (
    BudgetBalanceView,
    Ledger,
    LedgerStore,
    compact_budget_line,
    file_digest,
    publish_artifact,
    read_strict_json,
    utc_now,
)
from .python_bridge import GoalAdapter, catalog, ingest_workbench_python_evidence
from .receipts import (
    build_cache_partitions,
    build_tool_receipt,
    deduplicate_stdout_footers,
    ensure_64hex_digest,
    resolve_release_metadata,
)
from .slice_review import _finite_float, resolve_commit_slice_review
from .verifier import HumanReviewAdapter, VerifierAdapter

# Single-tool abnormal-packet guard aligned with pyrua/configs/codex-config.toml
# (`tool_output_token_limit = 100000` tokens * ~4 chars/token: "a guard against a megabyte printed by mistake").
MAX_SINGLE_TOOL_STDOUT_CHARS = 400_000


def _guard_abnormal_tool_stdout(text: str, *, artifact_id: str | None = None) -> str:
    """Pass normal outputs verbatim; symmetrically trim only accidental megabyte-scale outputs."""
    if len(text) <= MAX_SINGLE_TOOL_STDOUT_CHARS:
        return text
    ref_hint = f" Full output persisted in artifact_id={artifact_id}." if artifact_id else ""
    probe_marker = f"\n\n[single_tool_output_guard: omitted {len(text)} chars from oversized output ({len(text)} chars total).{ref_hint}]\n\n"
    avail = MAX_SINGLE_TOOL_STDOUT_CHARS - len(probe_marker)
    if avail < 2:
        return text[:MAX_SINGLE_TOOL_STDOUT_CHARS]
    head = avail // 2
    tail = avail - head
    omitted = len(text) - head - tail
    if omitted <= 0:
        return text[:MAX_SINGLE_TOOL_STDOUT_CHARS]
    marker = f"\n\n[single_tool_output_guard: omitted {omitted} chars from oversized output ({len(text)} chars total).{ref_hint}]\n\n"
    return text[:head] + marker + text[-tail:]


class DomainTools:
    """Authoritative Harness runtime owning ledger, goal state, budget, and 4-tool dispatch."""

    def __init__(self, config_path: Path | str | Mapping[str, Any]):
        if isinstance(config_path, Mapping):
            self.config = copy.deepcopy(dict(config_path))
            self.config_path = None
            base_dir = Path.cwd()
        else:
            p = Path(config_path).resolve()
            self.config_path = p
            self.config = strict_loads(p.read_text(encoding="utf-8"))
            base_dir = p.parent

        raw_root = str(self.config.get("root") or self.config.get("run_root") or ".")
        root_p = Path(raw_root)
        self.root = (root_p if root_p.is_absolute() else (base_dir / root_p)).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.task_id = str(self.config.get("task_id") or "task_default")
        self.run_id = str(self.config.get("run_id") or self.root.name)
        self.inputs = dict(self.config.get("inputs") or {})
        self._verify_mujoco_version_parity()
        self.pipeline = self._resolve_pipeline_dir(base_dir)
        self.resource_config = self._build_resource_config()
        self.release_info = resolve_release_metadata(self.config, catalog(self.config))
        self.store = LedgerStore(self.root / "repair" / "ledger")
        self.store.ensure_task(self.task_id, initial_state={"run_id": self.run_id})
        self.ledger = Ledger(self)
        self.daemon: DomainDaemon | None = None
        self._verifier: VerifierAdapter = HumanReviewAdapter()
        self._runtime_cache: Any = None
        self._runtime_cache_sig: tuple[Any, ...] | None = None
        self._model_cache: Any = None
        self._scene_cache: Any = None
        self._scene_sources: tuple[str, str, str] | None = None
        self._resolved_request_path: str | None = None
        self._renderer: Any = None
        self._bg_worker_factories: dict[str, Callable[[Any], Any]] = {}
        self._bg_workers: dict[str, Any] = {}
        self._midrun_checker: Callable[[dict[str, Any]], dict[str, Any]] | None = None
        self._rgb_resolver_cache: Callable[[float], Any] | None = None
        self._camera_track_cache: Mapping[str, Any] | None = None

    @property
    def release_id(self) -> str:
        return str(self.release_info.get("release_id") or "clean_v1")

    def register_background_worker(self, name: str, factory: Callable[[Any], Any]) -> Any:
        """Register and start a decoupled background worker (forwarded to DomainDaemon if active)."""
        if self.daemon is not None:
            return self.daemon.register_background_worker(name, factory)
        wname = str(name or "").strip()
        if not wname:
            raise ValueError("Background worker name must be non-empty")
        if not callable(factory):
            raise TypeError("Background worker factory must be callable")
        self._bg_worker_factories[wname] = factory
        instance = factory(self)
        start_fn = getattr(instance, "start", None)
        if callable(start_fn):
            start_fn()
        self._bg_workers[wname] = instance
        return instance

    def set_verifier(self, adapter: VerifierAdapter) -> None:
        self._verifier = adapter

    def set_midrun_checker(self, checker: Callable[[dict[str, Any]], dict[str, Any]] | None) -> None:
        self._midrun_checker = checker

    def set_workbench_context(self, ctx: Any) -> None:
        old = self._runtime_cache
        if old is not None and old is not ctx:
            close_fn = getattr(old, "close", None)
            if callable(close_fn):
                close_fn()
        self._runtime_cache = ctx
        self._runtime_cache_sig = None

    def close(self) -> None:
        """Idempotently close cached WorkbenchContext(s), renderer, and direct workers."""
        cache = self._runtime_cache
        renderer = self._renderer
        workers = list(self._bg_workers.values()) if (self._bg_workers and self.daemon is None) else []
        self._runtime_cache = None
        self._runtime_cache_sig = None
        self._renderer = None
        self._bg_workers.clear()
        self._model_cache = None
        self._scene_cache = None
        self._scene_sources = None
        self._resolved_request_path = None
        self._rgb_resolver_cache = None
        self._camera_track_cache = None
        self._staged_resolver_cache = None

        if cache is not None:
            if isinstance(cache, Mapping):
                items = list(cache.values())
            elif isinstance(cache, (list, tuple, set)):
                items = list(cache)
            else:
                items = [cache]
            for ctx_obj in items:
                close_fn = getattr(ctx_obj, "close", None)
                if callable(close_fn):
                    close_fn()

        if renderer is not None:
            r_close = getattr(renderer, "close", None)
            if callable(r_close):
                r_close()

        for worker in workers:
            for m_name in ("stop", "close", "shutdown"):
                fn = getattr(worker, m_name, None)
                if callable(fn):
                    fn()
                    break

    def budget_balance_view(self) -> BudgetBalanceView:
        return self.ledger.balance_view()

    def state(self) -> dict[str, Any]:
        return self.store.load(self.task_id, include_artifacts=True)

    def register(
        self,
        path: Path | str,
        origin: str = "unknown",
        *,
        dependencies: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        p = Path(path).resolve()
        sha = file_digest(p)
        aid = "art_" + hashlib.sha256(f"{sha}:{p.name}:{origin}".encode("utf-8")).hexdigest()[:24]
        item = {
            "artifact_id": aid,
            "path": str(p),
            "sha256": sha,
            "size_bytes": p.stat().st_size,
            "origin": origin,
            "dependencies": list(dependencies),
            "metadata": dict(metadata or {}),
            "registered_at": utc_now(),
        }
        self.store.put_artifact(self.task_id, aid, item)
        return aid

    @staticmethod
    def _extract_compiler_mujoco_version(doc: Mapping[str, Any]) -> tuple[str | None, str | None]:
        if not isinstance(doc, Mapping):
            return None, None
        repair_cfg = doc.get("repair") if isinstance(doc.get("repair"), Mapping) else {}
        compute_cfg = doc.get("compute") if isinstance(doc.get("compute"), Mapping) else {}
        env_cfg = doc.get("environment") if isinstance(doc.get("environment"), Mapping) else {}
        expected_ver: str | None = None
        for container in (doc, repair_cfg, compute_cfg, env_cfg):
            raw_v = container.get("compiler_mujoco_version")
            if isinstance(raw_v, str) and raw_v.strip():
                expected_ver = raw_v.strip()
                break
        py_hint: str | None = None
        for raw_py in (
            repair_cfg.get("worker_python"),
            doc.get("python"),
            compute_cfg.get("worker_python"),
            compute_cfg.get("python"),
        ):
            if isinstance(raw_py, str) and raw_py.strip():
                py_hint = raw_py.strip()
                break
        return expected_ver, py_hint

    def _verify_mujoco_version_parity(self) -> None:
        """Fail fast when declared ``compiler_mujoco_version`` disagrees with live ``mujoco.__version__``."""
        expected_ver, py_hint = self._extract_compiler_mujoco_version(self.config)
        src_label = str(self.config_path) if self.config_path is not None else "config"
        if expected_ver is None:
            cand_paths: list[Path] = [
                self.root / "RUN_MACHINE.json",
                self.root.parent / "RUN_MACHINE.json",
            ]
            if self.config_path is not None:
                cand_paths.append(self.config_path.parent / "RUN_MACHINE.json")
                cand_paths.append(self.config_path.parent.parent / "RUN_MACHINE.json")
            parent_run = self.config.get("parent_run_dir")
            if isinstance(parent_run, str) and parent_run.strip():
                cand_paths.append(Path(parent_run.strip()) / "RUN_MACHINE.json")
            seen: set[str] = set()
            for cand in cand_paths:
                try:
                    if cand.is_symlink() or not cand.is_file():
                        continue
                    key = str(cand.resolve())
                except OSError:
                    continue
                if key in seen:
                    continue
                seen.add(key)
                try:
                    doc = json.loads(cand.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(doc, Mapping):
                    continue
                found_ver, found_py = self._extract_compiler_mujoco_version(doc)
                if found_ver is not None:
                    expected_ver = found_ver
                    if not py_hint and found_py:
                        py_hint = found_py
                    src_label = str(cand)
                    break
        if expected_ver is None:
            return
        import mujoco

        live_ver = str(getattr(mujoco, "__version__", "") or "").strip()
        if live_ver != expected_ver:
            env_hint = (
                f" Switch to configured Python environment {py_hint!r} (or an environment with mujoco=={expected_ver})."
                if py_hint
                else f" Switch python / repair.worker_python to an environment with mujoco=={expected_ver}."
            )
            raise RuntimeError(
                f"Cross-host MuJoCo version parity mismatch ({src_label}): "
                f"compiler_mujoco_version={expected_ver!r} != live mujoco.__version__={live_ver!r} "
                f"(current python={sys.executable!r}).{env_hint}"
            )

    def _resolve_pipeline_dir(self, base_dir: Path) -> Path:
        default_pipe = (Path(__file__).resolve().parents[1] / "pass1").resolve()
        raw_pipe = self.config.get("pipeline_root")
        if raw_pipe:
            cand = Path(str(raw_pipe))
            cand = (cand if cand.is_absolute() else (base_dir / cand)).resolve()
            if cand.is_dir() and (
                (cand.parent / "core" / "sim" / "bimanual.py").is_file()
                or (cand.parent / "operation_library_v1").is_dir()
            ):
                return cand
        return default_pipe

    def _build_resource_config(self) -> dict[str, Any]:
        raw_gpu = self.config.get("gpu_resources")
        if not isinstance(raw_gpu, Mapping):
            raw_gpu = self.config.get("compute_resources")
        gpu_cfg = copy.deepcopy(dict(raw_gpu)) if isinstance(raw_gpu, Mapping) else {}
        default_state_dir = (self.root / "gpu_resources").resolve()
        raw_state_dir = gpu_cfg.get("state_dir")
        if raw_state_dir:
            sd = Path(str(raw_state_dir))
            state_dir = (sd if sd.is_absolute() else (self.root / sd)).resolve()
        else:
            state_dir = default_state_dir
        raw_lock = gpu_cfg.get("legacy_lock") or self.config.get("compute_lock")
        if raw_lock:
            lk = Path(str(raw_lock))
            legacy_lock = (lk if lk.is_absolute() else (self.root / lk)).resolve()
        else:
            legacy_lock = (state_dir / "legacy.lock").resolve()
        devices = [str(d) for d in (gpu_cfg.get("devices") or ["0"])]
        raw_policies = gpu_cfg.get("policies")
        if isinstance(raw_policies, Mapping) and raw_policies:
            policies = copy.deepcopy(dict(raw_policies))
            policies.setdefault("physics", {"device": devices[0], "mode": "exclusive"})
        else:
            policies = {"physics": {"device": devices[0], "mode": "exclusive"}}
        reserve_mib = gpu_cfg.get("reserve_mib", 0)
        timeout_s = gpu_cfg.get("timeout_s", 300.0)
        return {
            "schema": "trajectory.gpu_resources.v1",
            "state_dir": str(state_dir),
            "legacy_lock": str(legacy_lock),
            "devices": devices,
            "policies": policies,
            "reserve_mib": reserve_mib,
            "timeout_s": timeout_s,
        }

    def _is_under_root(self, candidate: Path) -> bool:
        try:
            cand = candidate.resolve()
        except OSError:
            return False
        return cand == self.root or self.root in cand.parents

    def _is_configured_path(self, candidate: Path) -> bool:
        try:
            cand_resolved = candidate.resolve()
        except OSError:
            return False
        candidates: list[Any] = [self.inputs, self.config]
        for container in candidates:
            stack: list[Any] = [container]
            while stack:
                item = stack.pop()
                if isinstance(item, Mapping):
                    stack.extend(item.values())
                elif isinstance(item, (list, tuple, set)):
                    stack.extend(item)
                elif isinstance(item, (str, Path)):
                    raw_s = str(item).strip()
                    if not raw_s:
                        continue
                    try:
                        p = Path(raw_s)
                        p_res = (p if p.is_absolute() else (self.root / p)).resolve()
                        if p_res == cand_resolved:
                            return True
                    except (OSError, ValueError):
                        continue
        return False

    def _resolve_via_import_maps(self, target: str) -> Path | str | None:
        id_map_paths = (
            self.root / "input" / "IMPORT_ID_MAP.json",
            self.root / "repair" / "IMPORT_ID_MAP.json",
            self.root / "IMPORT_ID_MAP.json",
        )
        for mp in id_map_paths:
            if not mp.is_file():
                continue
            try:
                doc = read_strict_json(mp)
            except (OSError, ValueError):
                continue
            old_to_new = doc.get("old_to_new") if isinstance(doc, Mapping) else None
            if isinstance(old_to_new, Mapping) and target in old_to_new:
                mapped_val = str(old_to_new[target] or "").strip()
                if mapped_val:
                    p = Path(mapped_val)
                    cand = (p if p.is_absolute() else (self.root / p)).resolve()
                    if cand.is_file():
                        return cand
                    return mapped_val

        repair_cfg = self.config.get("repair") if isinstance(self.config.get("repair"), Mapping) else {}
        manifest_candidates: list[Path] = []
        if repair_cfg.get("import_manifest"):
            raw_im = Path(str(repair_cfg["import_manifest"]))
            manifest_candidates.append(raw_im if raw_im.is_absolute() else (self.root / raw_im))
        manifest_candidates.extend([
            self.root / "input" / "imported" / "IMPORT_MANIFEST.json",
            self.root / "IMPORT_MANIFEST.json",
        ])
        for imp_p in manifest_candidates:
            if not imp_p.is_file():
                continue
            try:
                mdoc = read_strict_json(imp_p)
            except (OSError, ValueError):
                continue
            if not isinstance(mdoc, Mapping):
                continue
            id_mapping = mdoc.get("id_mapping")
            if isinstance(id_mapping, Mapping) and target in id_mapping and isinstance(id_mapping[target], Mapping):
                entry = id_mapping[target]
                taid = str(entry.get("target_artifact_id") or "").strip()
                if taid:
                    return taid
                for pk in ("path", "archive_path"):
                    raw_ep = str(entry.get(pk) or "").strip()
                    if raw_ep:
                        ep = Path(raw_ep)
                        cand = (ep if ep.is_absolute() else (self.root / ep)).resolve()
                        if cand.is_file():
                            return cand
            imp_inputs = mdoc.get("inputs")
            if isinstance(imp_inputs, Mapping):
                for k in (target, f"source_artifact:{target}"):
                    if k in imp_inputs and imp_inputs[k]:
                        val = str(imp_inputs[k]).strip()
                        vp = Path(val)
                        cand = (vp if vp.is_absolute() else (self.root / vp)).resolve()
                        if cand.is_file():
                            return cand
                        return val
        return None

    def resolve(self, aid: Path | str) -> Path:
        """Resolve an artifact_id or configured/local path to a verified existing file Path."""
        key = str(aid or "").strip()
        require(bool(key), "binding_mismatch", "Artifact reference must be non-empty")
        seen: set[str] = set()
        cur = key
        while cur and cur not in seen:
            seen.add(cur)
            art = self.store.get_artifact(self.task_id, cur)
            if isinstance(art, Mapping) and art.get("path"):
                raw_p = Path(str(art["path"]))
                cand = (raw_p if raw_p.is_absolute() else (self.root / raw_p)).resolve()
                require(cand.is_file(), "binding_mismatch", f"Artifact file missing on disk: {cand}")
                expected_sha = str(art.get("sha256") or "").strip().lower()
                if len(expected_sha) == 64:
                    require(file_digest(cand) == expected_sha, "binding_mismatch", f"Artifact changed: {cur}")
                return cand

            mapped = self.inputs.get(cur)
            if mapped is None:
                mapped = self.inputs.get(f"source_artifact:{cur}")
            if mapped is not None:
                m_str = str(mapped).strip()
                if m_str and m_str not in seen:
                    if self.store.get_artifact(self.task_id, m_str) is not None:
                        cur = m_str
                        continue
                    mp = Path(m_str)
                    cand = (mp if mp.is_absolute() else (self.root / mp)).resolve()
                    if cand.is_file():
                        return cand
                    cur = m_str
                    continue

            imp_target = self._resolve_via_import_maps(cur)
            if imp_target is not None:
                if isinstance(imp_target, Path):
                    return imp_target
                if imp_target not in seen:
                    cur = imp_target
                    continue
            break

        p_raw = Path(key)
        cand = (p_raw if p_raw.is_absolute() else (self.root / p_raw)).resolve()
        if cand.is_file() and (self._is_under_root(cand) or self._is_configured_path(cand)):
            return cand
        raise ProtocolError("binding_mismatch", f"Unknown or unconfigured artifact: {key}")

    def _resolve_goal_root_info(self) -> dict[str, Any]:
        head = self.ledger.head(self.ledger.snapshot())
        info: dict[str, Any] = {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "head_revision": head["revision"],
        }
        prefixes = head.get("prefixes") or ()
        if prefixes:
            info["head_decision_id"] = prefixes[-1].get("decision_receipt_artifact_id")
            info["head_reference_s"] = (head.get("start_ref") or {}).get("reference_time_s")
        repair_cfg = self.config.get("repair") if isinstance(self.config.get("repair"), Mapping) else {}
        stop_s = self.config.get("stop_after_reference_s")
        if stop_s is None:
            stop_s = repair_cfg.get("stop_after_reference_s")
        if stop_s is None:
            domain_p = self.root / "DOMAIN.json"
            if domain_p.is_file():
                try:
                    dom = json.loads(domain_p.read_text(encoding="utf-8"))
                    stop_s = dom.get("stop_after_reference_s")
                    if stop_s is None and isinstance(dom.get("repair"), Mapping):
                        stop_s = dom["repair"].get("stop_after_reference_s")
                except (OSError, ValueError) as exc:
                    sys.stderr.write(f"[goal_root_info_warning] failed reading DOMAIN.json: {exc}\n")
        if stop_s is not None:
            info["stop_after_reference_s"] = float(stop_s)
        from .task_clock import resolve_frozen_task_end_reference_s

        loaded_scene = getattr(self, "_scene_cache", None)
        try:
            task_end_s, task_end_src = resolve_frozen_task_end_reference_s(
                self.config,
                root=self.root,
                inputs=self.inputs,
                scene=loaded_scene,
            )
        except ValueError as exc:
            raise ProtocolError("invalid_config", str(exc)) from exc
        if task_end_s is not None:
            info["task_end_reference_s"] = float(task_end_s)
            if task_end_src:
                info["task_end_source"] = task_end_src
        desc = self.config.get("task_description") or self.inputs.get("task_description") or self.config.get("goal")
        info["frozen_task_description"] = str(desc).strip() if desc else f"task:{self.task_id}"
        return info

    def _compute_stop_target_sync(
        self,
        root_info: Mapping[str, Any],
        gs: Mapping[str, Any],
        expected_stop: Any = None,
    ) -> dict[str, Any]:
        domain_stop = _finite_float(root_info.get("stop_after_reference_s"))
        rg = gs.get("root_goal") if isinstance(gs.get("root_goal"), Mapping) else {}
        gs_stop = _finite_float(rg.get("stop_after_reference_s"))
        if gs_stop is None:
            gs_stop = _finite_float(gs.get("stop_target_s"))
        exp_stop = _finite_float(expected_stop)
        vals = [v for v in (domain_stop, gs_stop, exp_stop) if v is not None]
        consistent = len(vals) < 2 or all(abs(v - vals[0]) <= 1e-6 for v in vals[1:])
        return {
            "consistent": consistent,
            "expected_stop_after_reference_s": exp_stop,
            "domain_stop_after_reference_s": domain_stop,
            "goal_state_stop_after_reference_s": gs_stop,
        }

    def _find_batch_handle_path(self, batch_ref: str) -> Path | None:
        if not batch_ref:
            return None
        cand_direct = Path(batch_ref)
        if cand_direct.is_dir() and (cand_direct / "BATCH_HANDLE.json").is_file():
            return cand_direct / "BATCH_HANDLE.json"
        for base_dir in (
            self.root / "repair" / "workbench_batches",
            self.root / "workbench_batches",
            self.root / "batches",
        ):
            hp = base_dir / batch_ref / "BATCH_HANDLE.json"
            if hp.is_file():
                return hp
        return None

    def _resolve_batch_and_cid_by_handle(self, handle_or_cid: str) -> tuple[str, str]:
        target = str(handle_or_cid or "").strip()
        if not target:
            return "", ""
        if ":" in target:
            bref_part, cid_part = target.split(":", 1)
            if self._find_batch_handle_path(bref_part) is not None:
                return bref_part, cid_part
        gs = wg.load_goal_state(self.root, init_if_missing=False)
        if isinstance(gs, Mapping):
            hs = gs.get("hook_state") or {}
            pool = []
            if isinstance(hs.get("last_batch"), Mapping):
                pool.append(hs["last_batch"])
            for rb in reversed(list(hs.get("recent_batches") or ())):
                if isinstance(rb, Mapping):
                    pool.append(rb)
            for bdoc in pool:
                bref = str(bdoc.get("batch_ref") or "").strip()
                for c in bdoc.get("candidates") or ():
                    if not isinstance(c, Mapping):
                        continue
                    if str(c.get("candidate_handle") or "") == target or str(c.get("candidate_id") or "") == target:
                        return bref, str(c.get("candidate_id") or target)
        for base_dir in (self.root / "repair" / "workbench_batches", self.root / "workbench_batches", self.root / "batches"):
            if not base_dir.is_dir():
                continue
            for hp in sorted(base_dir.glob("*/BATCH_HANDLE.json")):
                try:
                    hdoc = read_strict_json(hp)
                except (OSError, ValueError):
                    continue
                bref = str(hdoc.get("batch_ref") or hp.parent.name)
                rows_p = hp.parent / str(hdoc.get("rows_json") or "ROWS.json")
                rows_l = list(hdoc.get("rows") or ())
                if not rows_l and rows_p.is_file():
                    try:
                        rdoc = read_strict_json(rows_p)
                        rows_l = rdoc if isinstance(rdoc, list) else list((rdoc or {}).get("rows") or ())
                    except (OSError, ValueError):
                        rows_l = []
                for r in rows_l:
                    if isinstance(r, Mapping) and (
                        str(r.get("candidate_handle") or "") == target
                        or str(r.get("candidate_id") or "") == target
                        or str(r.get("cid") or "") == target
                    ):
                        return bref, str(r.get("candidate_id") or r.get("cid") or target)
                scalar_idx = hdoc.get("scalar_index") or {}
                if target in scalar_idx:
                    return bref, target
        return "", target

    # -----------------------------------------------------------------------
    # Internal Repair Goal & Read Endpoints
    # -----------------------------------------------------------------------

    def internal_repair_goal(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        req = dict(params or {})
        action = str(req.get("goal_action") or req.get("action") or "status").strip()
        root_info = self._resolve_goal_root_info()
        replay_seq = req.get("replay_event_seq")
        event_id = req.get("event_id")
        try:
            if action in ("status", "get", "read"):
                st = wg.load_goal_state(self.root, init_if_missing=True, root_goal_info=root_info)
                assert st is not None
                stop_sync = self._compute_stop_target_sync(root_info, st, req.get("expected_stop_after_reference_s"))
                res_doc: dict[str, Any] = {
                    "ok": True,
                    "action": "status",
                    "stop_target_sync": stop_sync,
                    "goal_state": self.compact_goal_state(st),
                }
                if isinstance(req.get("commit_slice_request"), Mapping):
                    res_doc["slice_review"] = resolve_commit_slice_review(self, st, req["commit_slice_request"])
                return res_doc
            if action == "set_operational_goals":
                st = wg.set_operational_goals(
                    self.root,
                    req.get("operational_goals") or req.get("goals") or (),
                    replace=bool(req.get("replace", True)),
                    root_goal_info=root_info,
                    replay_event_seq=replay_seq,
                    event_id=event_id,
                )
            elif action == "update_goal":
                extra = {
                    k: v
                    for k, v in req.items()
                    if k not in ("goal_action", "action", "goal_id", "replay_event_seq", "event_id", "expected_stop_after_reference_s")
                }
                st = wg.update_goal(
                    self.root,
                    str(req.get("goal_id") or ""),
                    root_goal_info=root_info,
                    replay_event_seq=replay_seq,
                    event_id=event_id,
                    **extra,
                )
            elif action == "add_hypothesis":
                extra = {
                    k: v
                    for k, v in req.items()
                    if k not in ("goal_action", "action", "replay_event_seq", "event_id")
                }
                st = wg.add_hypothesis(self.root, root_goal_info=root_info, replay_event_seq=replay_seq, event_id=event_id, **extra)
            elif action == "falsify_hypothesis":
                extra = {
                    k: v
                    for k, v in req.items()
                    if k not in ("goal_action", "action", "hypothesis_id", "replay_event_seq", "event_id")
                }
                st = wg.falsify_hypothesis(
                    self.root,
                    str(req.get("hypothesis_id") or ""),
                    root_goal_info=root_info,
                    replay_event_seq=replay_seq,
                    event_id=event_id,
                    **extra,
                )
            elif action == "attach_goal":
                extra = {
                    k: v
                    for k, v in req.items()
                    if k not in ("goal_action", "action", "goal_id", "replay_event_seq", "event_id")
                }
                st = wg.attach_goal(
                    self.root,
                    str(req.get("goal_id") or ""),
                    root_goal_info=root_info,
                    replay_event_seq=replay_seq,
                    event_id=event_id,
                    **extra,
                )
            elif action == "increment_stop_reminder":
                return wg.increment_stop_reminder(
                    self.root,
                    state_key=str(req.get("state_key") or "default"),
                    reason=str(req.get("reason") or ""),
                    max_reminders=int(req.get("max_reminders", 1)),
                    root_goal_info=root_info,
                    replay_event_seq=replay_seq,
                    event_id=event_id,
                )
            elif action == "mark_prefinish_review_prompted":
                return wg.mark_prefinish_review_prompted(
                    self.root,
                    state_key=str(req.get("state_key") or ""),
                    prompted=bool(req.get("prompted", True)),
                    root_goal_info=root_info,
                    replay_event_seq=replay_seq,
                    event_id=event_id,
                )
            elif action == "record_independent_demo_review":
                st = wg.record_independent_demo_review(
                    self.root,
                    goal_id=str(req.get("goal_id") or ""),
                    verdict=req.get("verdict") or "pending_independent_review",
                    reviewer_id=str(req.get("reviewer_id") or "independent_reviewer"),
                    evidence_refs=req.get("evidence_refs") or (),
                    notes=req.get("notes"),
                    root_goal_info=root_info,
                    replay_event_seq=replay_seq,
                    event_id=event_id,
                )
            else:
                raise ValueError(f"Unsupported internal_repair_goal action {action!r}")
            return {"ok": True, "action": action, "goal_state": self.compact_goal_state(st)}
        except (KeyError, ValueError, TypeError, OSError) as exc:
            return wg.structured_goal_error(exc, replay_event_seq=replay_seq, event_id=event_id, context={"action": action})

    def internal_repair_read(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        req = dict(params) if isinstance(params, Mapping) and params else {"view": "goal_state"}
        view = str(req.get("view") or "goal_state")
        root_info = self._resolve_goal_root_info()
        snap = self.ledger.snapshot()
        head = self.ledger.head(snap)
        head_rev = int(head["revision"])
        ledger_rev = self.ledger.revision(snap)

        if view == "finish_preflight":
            from .execution_ops import evaluate_finish_preflight

            pf_params = req.get("parameters") if isinstance(req.get("parameters"), Mapping) else {}
            pf_raw = evaluate_finish_preflight(self, pf_params)
            pf_pub = {k: v for k, v in pf_raw.items() if not str(k).startswith("_")}
            return {"content": [{"type": "text", "text": canonical(pf_pub).decode("utf-8")}], "details": {}, "isError": False}

        if view == "opening_summary":
            from .opening_baseline import build_opening_summary, ensure_opening_baseline_eval

            win_req = req.get("window_s") if isinstance(req.get("window_s"), (list, tuple)) and len(req.get("window_s")) == 2 else None
            if req.get("run_baseline_eval") is True:
                os_doc = ensure_opening_baseline_eval(self, window_s=win_req)
            else:
                model_o, scene_o = self._load_model_and_scene()
                pc_o = (self.config.get("repair") or {}).get("phase_contract") or self.config.get("phase_contract")
                if not isinstance(pc_o, Mapping) and scene_o is not None:
                    cc_o = getattr(scene_o, "coupling_contract", None)
                    if isinstance(cc_o, Mapping) and isinstance(cc_o.get("phase_interaction_contract"), Mapping):
                        pc_o = cc_o["phase_interaction_contract"]
                eff_win_o = (
                    (float(win_req[0]), float(win_req[1]))
                    if win_req is not None
                    else self._resolve_default_window_s(head, root_info)
                )
                _, start_dig_o = self._resolve_start_state_for_head(head)
                os_doc = build_opening_summary(
                    self,
                    scene=scene_o,
                    model=model_o,
                    phase_contract=pc_o if isinstance(pc_o, Mapping) else None,
                    root_info=root_info,
                    head=head,
                    start_state_digest=start_dig_o,
                    window_s=eff_win_o,
                )
            details_out: dict[str, Any] = {}
            if req.get("include_overview_image") is True:
                overview_img: dict[str, Any] | None = None
                try:
                    from .opening_overview import render_opening_rgb_2x2

                    rgb_res = self._rgb_resolver_cache
                    if rgb_res is None and self._runtime_cache is not None:
                        cand_res = getattr(self._runtime_cache, "_rgb_resolver", None)
                        if callable(cand_res):
                            rgb_res = cand_res
                    if rgb_res is None:
                        sources = self._scene_sources or self._resolve_scene_sources()
                        if sources is not None:
                            rgb_res = self._build_rgb_resolver(Path(sources[0]), Path(sources[1]))
                            if rgb_res is not None:
                                self._rgb_resolver_cache = rgb_res
                    if rgb_res is not None:
                        tc_o = os_doc.get("task_clock") if isinstance(os_doc.get("task_clock"), Mapping) else {}
                        t0_o = _finite_float(tc_o.get("start_reference_s"))
                        t1_o = _finite_float(tc_o.get("task_end_reference_s"))
                        win_ov: Sequence[float] | None = None
                        if t0_o is not None and t1_o is not None and t1_o > t0_o:
                            win_ov = (t0_o, t1_o)
                        else:
                            sw_o = tc_o.get("short_window_s")
                            if isinstance(sw_o, (list, tuple)) and len(sw_o) == 2:
                                sw0, sw1 = _finite_float(sw_o[0]), _finite_float(sw_o[1])
                                if sw0 is not None and sw1 is not None:
                                    win_ov = (sw0, sw1)
                        if win_ov is not None:
                            overview_img = render_opening_rgb_2x2(
                                rgb_res,
                                win_ov,
                                cache_dir=Path(self.root) / "repair",
                            )
                except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
                    overview_img = None
                details_out["opening_overview_image"] = overview_img
            return {"content": [{"type": "text", "text": canonical(os_doc).decode("utf-8")}], "details": details_out, "isError": False}

        if view == "goal_state":
            if req.get("goal_action") or (req.get("action") and req.get("action") not in ("read", "get", "status")):
                res_doc = self.internal_repair_goal(req)
            else:
                try:
                    gs = wg.load_goal_state(self.root, init_if_missing=True, root_goal_info=root_info)
                    assert gs is not None
                    stop_sync = self._compute_stop_target_sync(root_info, gs, req.get("expected_stop_after_reference_s"))
                    res_doc = {
                        "ok": True,
                        "view": "goal_state",
                        "stop_target_sync": stop_sync,
                        "goal_state": self.compact_goal_state(gs, head=head),
                    }
                    if isinstance(req.get("commit_slice_request"), Mapping):
                        slice_rev = resolve_commit_slice_review(self, gs, req["commit_slice_request"])
                        res_doc["slice_review"] = slice_rev
                        if req.get("midrun_visual_check") is True:
                            res_doc["midrun_check"] = self.run_midrun_visual_check(
                                req["commit_slice_request"],
                                slice_review=slice_rev,
                            )
                        elif req.get("prepare_midrun_bundle") is True:
                            if self._midrun_checker is not None:
                                res_doc["midrun_check"] = self.run_midrun_visual_check(
                                    req["commit_slice_request"],
                                    slice_review=slice_rev,
                                )
                            else:
                                res_doc["midrun_bundle"] = self._prepare_midrun_bundle(
                                    req["commit_slice_request"],
                                    slice_review=slice_rev,
                                )
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                    res_doc = wg.structured_goal_error(exc, context={"view": "goal_state"})
            return {"content": [{"type": "text", "text": canonical(res_doc).decode("utf-8")}], "details": {}, "isError": False}

        gs = wg.load_goal_state(self.root, init_if_missing=True, root_goal_info=root_info)
        gs_compact = self.compact_goal_state(gs, head=head)
        ep_id = str(req.get("episode_id") or "global")
        budget_rem = self.ledger.remaining(state=snap)
        cache_snapshot = build_cache_partitions(
            head=head,
            goal_state_summary=gs_compact,
            budget=budget_rem,
            ledger_revision=ledger_rev,
            episode_id=ep_id,
        )
        receipt_details = build_tool_receipt(
            event_id=f"status:rev{ledger_rev}:{head_rev}",
            task_id=self.task_id,
            run_id=self.run_id,
            release_id=self.release_id,
            ledger_revision=ledger_rev,
            expected_previous_revision=ledger_rev,
            head_revision=head_rev,
            cache_snapshot=cache_snapshot,
            episode_id=ep_id if req.get("episode_id") else None,
        )
        status_doc = {
            "ok": True,
            "view": view,
            "execution_head": head,
            "budget": budget_rem,
            "goal_state": gs_compact,
        }
        return {
            "content": [{"type": "text", "text": canonical(status_doc).decode("utf-8")}],
            "details": receipt_details,
            "isError": False,
        }

    # -----------------------------------------------------------------------
    # 4-Tool Dispatch: python / commit / rewind / finish
    # -----------------------------------------------------------------------

    def call(self, name: str, params: Mapping[str, Any] | None, call_id: str) -> dict[str, Any]:
        defs = {x["name"]: x for x in catalog(self.config)}
        require(name in defs, "capability_unavailable", f"Unknown or disallowed domain tool {name!r}")
        p = dict(params or {})
        validate(p, defs[name]["parameters"])
        if name == "python":
            return self._call_python(p, call_id)
        if name == "commit":
            return execute_commit(self, p, call_id)
        if name == "rewind":
            return execute_rewind(self, p, call_id)
        if name == "finish":
            return execute_finish(self, p, call_id)
        raise ProtocolError("capability_unavailable", f"Unsupported tool {name!r}")

    def _prepare_midrun_bundle(
        self,
        commit_slice_request: Mapping[str, Any],
        *,
        slice_review: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        from verifier.midrun_check import prepare_midrun_bundle_from_tools

        return prepare_midrun_bundle_from_tools(
            self,
            commit_slice_request,
            slice_review=slice_review,
        )

    def run_midrun_visual_check(
        self,
        commit_slice_request: Mapping[str, Any],
        *,
        slice_review: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        from verifier.midrun_check import (
            DEFAULT_MIDRUN_CHECK_TIMEOUT_S,
            parse_midrun_response,
            run_midrun_visual_check as _run_midrun,
        )

        bundle = self._prepare_midrun_bundle(commit_slice_request, slice_review=slice_review)
        status = str(bundle.get("status") or "")
        if status == "error":
            return {
                "status": "BLOCK",
                "blocking_axes": ["render_error"],
                "objective_discrepancy": str(bundle.get("objective_discrepancy") or "Mid-run render error"),
            }
        if status != "ready":
            return bundle
        if self._midrun_checker is not None:
            try:
                raw = self._midrun_checker(bundle)
                if isinstance(raw, Mapping):
                    return parse_midrun_response(json.dumps(dict(raw)))
                return parse_midrun_response(str(raw or ""))
            except Exception as exc:
                return {
                    "status": "BLOCK",
                    "blocking_axes": ["verifier_error"],
                    "objective_discrepancy": f"Mid-run checker failed ({type(exc).__name__}: {exc})",
                }
        repair_cfg = self.config.get("repair") if isinstance(self.config.get("repair"), Mapping) else {}
        raw_timeout_ms = self.config.get("midrun_visual_check_timeout_ms")
        if raw_timeout_ms is None:
            raw_timeout_ms = repair_cfg.get("midrun_visual_check_timeout_ms")
        timeout_s = DEFAULT_MIDRUN_CHECK_TIMEOUT_S
        if raw_timeout_ms is not None:
            if isinstance(raw_timeout_ms, bool):
                raise ValueError(f"midrun_visual_check_timeout_ms must be finite and > 0, got {raw_timeout_ms!r}")
            timeout_ms_val = float(raw_timeout_ms)
            if not math.isfinite(timeout_ms_val) or timeout_ms_val <= 0.0:
                raise ValueError(f"midrun_visual_check_timeout_ms must be finite and > 0, got {raw_timeout_ms!r}")
            timeout_s = timeout_ms_val / 1000.0
        return _run_midrun(bundle, timeout_s=timeout_s)

    def _resolve_candidate_for_commit(self, params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        return resolve_candidate_for_commit(self, params)

    def _resolve_scene_sources(self) -> tuple[str, str, str] | None:
        if self._scene_sources is not None:
            return self._scene_sources
        from core.shims.repair_min.scheduler import source_inputs

        candidates: list[str] = []
        for container in (self.inputs, self.config):
            if not isinstance(container, Mapping):
                continue
            for key in ("request", "trajectory_request", "request_artifact_id"):
                val = container.get(key)
                if val is not None and str(val).strip():
                    candidates.append(str(val).strip())
        if (self.root / "TRAJECTORY_REQUEST.json").is_file():
            candidates.append("TRAJECTORY_REQUEST.json")

        for cand in candidates:
            try:
                req_path = self.resolve(cand)
            except (ProtocolError, FileNotFoundError, OSError, ValueError):
                continue
            if not req_path.is_file():
                continue
            try:
                clip, cfg, ref = source_inputs({"request_path": str(req_path)})
            except (ProtocolError, KeyError, TypeError, ValueError, OSError):
                continue
            if Path(clip).exists() and Path(cfg).is_file() and Path(ref).is_file():
                self._resolved_request_path = str(req_path.resolve())
                self._scene_sources = (str(Path(clip).resolve()), str(Path(cfg).resolve()), str(Path(ref).resolve()))
                return self._scene_sources

        c_raw = self.inputs.get("clip") or self.inputs.get("clip_dir") or self.config.get("clip")
        g_raw = self.inputs.get("config") or self.inputs.get("config_json") or self.config.get("scene_config")
        r_raw = self.inputs.get("reference") or self.inputs.get("retarget_npz") or self.config.get("reference")
        if c_raw and g_raw and r_raw:
            try:
                c_p = self.resolve(str(c_raw))
                g_p = self.resolve(str(g_raw))
                r_p = self.resolve(str(r_raw))
                if c_p.exists() and g_p.is_file() and r_p.is_file():
                    self._scene_sources = (str(c_p), str(g_p), str(r_p))
                    return self._scene_sources
            except (ProtocolError, FileNotFoundError, OSError, ValueError):
                pass
        return None

    def _build_rgb_resolver(self, clip_dir: Path, config_path: Path) -> Callable[[float], Any] | None:
        try:
            from core.review._video_stream import resolve_video_seek_time_s
            from core.review.closeup_roi import decode_native_rgb_frame
            from core.sim.common import load_clip
            from library.review_triptych import _resolve_video_path, _try_decode_video_frame, _try_load_camera_track
        except Exception:
            return None

        try:
            meta, _ = load_clip(clip_dir)
        except Exception:
            return None
        video_path = _resolve_video_path(meta, clip_dir, config_path)
        if video_path is None:
            for cand in (clip_dir / "source.mp4", clip_dir.parent / "source.mp4", config_path.parent / "source.mp4"):
                if cand.is_file():
                    video_path = cand
                    break
        if video_path is None or not video_path.is_file():
            return None

        cam_track = _try_load_camera_track(clip_dir, config_path)

        def _resolve_rgb(t_s: float, *, native_only: bool = False) -> Any:
            doc = decode_native_rgb_frame(video_path, float(t_s), camera_track=cam_track)
            if doc.get("delivered") and doc.get("rgb") is not None:
                return doc
            if native_only:
                return doc
            # Overview-only thumbnail fallback: explicitly marked is_native=False so close-ups
            # NEVER upscale 384x216 and misrepresent it as native resolution.
            eff_pts = resolve_video_seek_time_s(
                video_path,
                time_s=float(t_s),
                source_pts_s=doc.get("source_pts_s"),
                frame_index=doc.get("frame_index"),
                relative_to_start=True,
            )
            thumb_im, thumb_status = _try_decode_video_frame(
                video_path,
                float(t_s),
                384,
                216,
                source_pts_s=eff_pts if eff_pts is not None else doc.get("source_pts_s"),
                frame_index=doc.get("frame_index"),
            )
            if thumb_im is not None and thumb_status == "delivered":
                return {
                    **doc,
                    "status": "thumbnail_fallback",
                    "delivered": True,
                    "is_native": False,
                    "decode_backend": "ffmpeg_thumbnail_384x216",
                    "rgb": np.ascontiguousarray(np.asarray(thumb_im.convert("RGB"), dtype=np.uint8)),
                    "width": int(thumb_im.width),
                    "height": int(thumb_im.height),
                }
            return doc

        _resolve_rgb.video_path = video_path  # type: ignore[attr-defined]
        _resolve_rgb.camera_track = cam_track  # type: ignore[attr-defined]
        return _resolve_rgb

    def _build_staged_snapshot_resolver(
        self,
        scene: Any,
        clip_dir: Path,
        reference_path: Path,
    ) -> Callable[[float], Mapping[str, Any] | None] | None:
        from core.review.closeup_roi import build_staged_snapshot_resolver

        return build_staged_snapshot_resolver(scene, clip_dir, reference_path)

    def _resolve_native_contract_path(self) -> Path | None:
        for cand_key in ("native_contract", "native_contract_ref"):
            val = self.inputs.get(cand_key) or self.config.get(cand_key)
            if isinstance(val, Mapping) and val.get("path"):
                val = val["path"]
            if val is not None and str(val).strip():
                try:
                    resolved = self.resolve(str(val).strip())
                    if resolved.is_file():
                        return resolved
                except (ProtocolError, FileNotFoundError, OSError, ValueError):
                    pass
        try:
            resolved = self.resolve("native_contract")
            if resolved.is_file():
                return resolved
        except (ProtocolError, FileNotFoundError, OSError, ValueError):
            pass
        return None

    def _resolve_evaluation_contract_path(self) -> Path | None:
        def _unpack_ref(val: Any) -> str | None:
            if isinstance(val, Mapping):
                raw = val.get("artifact_id") or val.get("path")
                return str(raw).strip() if raw is not None and str(raw).strip() else None
            if val is not None and str(val).strip():
                return str(val).strip()
            return None

        repair_cfg = self.config.get("repair") if isinstance(self.config.get("repair"), Mapping) else {}
        candidates: list[Any] = []
        for cand_key in ("evaluation", "evaluation_contract", "evaluation_contract_ref"):
            candidates.append(self.inputs.get(cand_key))
            candidates.append(self.config.get(cand_key))
            candidates.append(repair_cfg.get(cand_key))
        for val in candidates:
            ref_str = _unpack_ref(val)
            if not ref_str:
                continue
            try:
                resolved = self.resolve(ref_str)
                if resolved.is_file():
                    return resolved
            except (ProtocolError, FileNotFoundError, OSError, ValueError):
                pass
        # Authoritative protocol-graph fallback matching core/frozen/final_review.py authority(service)
        for proto_val in (
            repair_cfg.get("experiment_protocol_ref"),
            self.config.get("experiment_protocol_ref"),
            self.inputs.get("experiment_protocol"),
            "experiment_protocol",
        ):
            proto_ref = _unpack_ref(proto_val)
            if not proto_ref:
                continue
            try:
                proto_path = self.resolve(proto_ref)
                if not proto_path.is_file():
                    continue
                proto_doc = json.loads(proto_path.read_text(encoding="utf-8"))
                ev_ref = _unpack_ref(proto_doc.get("evaluation_contract_ref")) if isinstance(proto_doc, Mapping) else None
                if ev_ref:
                    resolved = self.resolve(ev_ref)
                    if resolved.is_file():
                        return resolved
            except (ProtocolError, FileNotFoundError, OSError, ValueError):
                pass
        try:
            resolved = self.resolve("evaluation")
            if resolved.is_file():
                return resolved
        except (ProtocolError, FileNotFoundError, OSError, ValueError):
            pass
        return None

    def _build_contract_eval_hooks(
        self,
        *,
        start_state_vec: np.ndarray | None,
        head_step: int,
        win_s: tuple[float, float],
    ) -> tuple[Callable[[], Any] | None, Callable[..., dict[str, Any]] | None]:
        sources = self._scene_sources or self._resolve_scene_sources()
        if sources is None:
            return None, None
        from .native_contract_eval import NativeContractEvaluator, SceneFactory

        scene_factory = SceneFactory(sources[0], sources[1], sources[2])
        nc_path = self._resolve_native_contract_path()
        ev_path = self._resolve_evaluation_contract_path()
        worker_eval_fn = None
        if nc_path is not None:
            worker_eval_fn = NativeContractEvaluator(
                sources[0],
                sources[1],
                sources[2],
                nc_path,
                start_state=start_state_vec,
                start_step=int(head_step),
                window_s=win_s,
                evaluation_contract_path=ev_path,
            )
        return scene_factory, worker_eval_fn

    def _load_model_and_scene(self) -> tuple[Any, Any]:
        self._verify_mujoco_version_parity()
        if self._model_cache is not None:
            return self._model_cache, self._scene_cache
        import mujoco

        scene = None
        model = None
        scene_factory = self.config.get("scene_factory")
        if callable(scene_factory):
            scene = scene_factory()
            model = getattr(scene, "m", None)
        if model is None:
            sources = self._resolve_scene_sources()
            if sources is not None:
                from core.sim.bimanual import Scene

                scene = Scene(sources[0], sources[1], sources[2])
                model = getattr(scene, "m", None)
        if model is None:
            for key in ("mjcf_path", "xml_path", "scene_xml", "model_xml"):
                raw_path = self.inputs.get(key) or self.config.get(key)
                if raw_path:
                    p = Path(str(raw_path))
                    cand = p if p.is_absolute() else (self.root / p)
                    if cand.is_file():
                        model = mujoco.MjModel.from_xml_path(str(cand))
                        break
                    if p.is_file():
                        model = mujoco.MjModel.from_xml_path(str(p))
                        break
        require(
            model is not None,
            "capability_unavailable",
            "No WorkbenchContext or MuJoCo model/scene configured for python tool",
        )
        self._model_cache = model
        self._scene_cache = scene
        return model, scene

    def _resolve_start_state_for_head(
        self,
        head: Mapping[str, Any],
        *,
        start_checkpoint_artifact_id: str | None = None,
    ) -> tuple[np.ndarray | None, str]:
        target_aid = str(start_checkpoint_artifact_id or "").strip()
        if not target_aid:
            target_aid = str(((head.get("start_ref") or {}).get("artifact_ref") or {}).get("artifact_id") or "").strip()
        state_vec: np.ndarray | None = None
        sha_raw = str((head.get("start_ref") or {}).get("state_sha256") or "")
        if target_aid:
            art = self.store.get_artifact(self.task_id, target_aid)
            if isinstance(art, Mapping):
                art_path = Path(str(art.get("path") or ""))
                if art_path.is_file():
                    try:
                        doc = read_strict_json(art_path)
                        if isinstance(doc, Mapping):
                            if doc.get("state_sha256"):
                                sha_raw = str(doc["state_sha256"])
                            raw_vec = (
                                doc.get("integration_state")
                                if doc.get("integration_state") is not None
                                else doc.get("state")
                            )
                            if raw_vec is not None:
                                state_vec = np.asarray(raw_vec, dtype=np.float64)
                            elif doc.get("qpos") is not None and doc.get("qvel") is not None:
                                qpos = np.asarray(doc["qpos"], dtype=np.float64).reshape(-1)
                                qvel = np.asarray(doc["qvel"], dtype=np.float64).reshape(-1)
                                state_vec = np.concatenate([np.array([float(doc.get("actual_time_s") or 0.0)]), qpos, qvel])
                    except (OSError, ValueError, TypeError):
                        state_vec = None
                if not sha_raw and art.get("sha256"):
                    sha_raw = str(art["sha256"])
        head_rev = int(head.get("revision") or 0)
        if state_vec is None and head_rev == 0 and not start_checkpoint_artifact_id:
            scene = self._scene_cache
            if scene is None:
                try:
                    _, scene = self._load_model_and_scene()
                except ProtocolError:
                    scene = None
            reset_vec = getattr(scene, "reset", None) if scene is not None else None
            if reset_vec is not None:
                state_vec = np.asarray(reset_vec, dtype=np.float64).copy()
                if not sha_raw:
                    from core.sim.bimanual import state_hash as bimanual_state_hash

                    sha_raw = bimanual_state_hash(state_vec)
        digest64 = ensure_64hex_digest(sha_raw, fallback_seed=f"{self.task_id}:{self.run_id}:head:{head_rev}:{target_aid}")
        return state_vec, digest64

    def _resolve_dt_s(self) -> float | None:
        sc = getattr(self, "_scene_cache", None)
        if sc is not None and getattr(sc, "dt", None) is not None:
            return _finite_float(getattr(sc, "dt"))
        mc = getattr(self, "_model_cache", None)
        if mc is not None and getattr(getattr(mc, "opt", None), "timestep", None) is not None:
            return _finite_float(mc.opt.timestep)
        return None

    def compact_goal_state(
        self,
        gs: Mapping[str, Any] | None,
        *,
        head: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Single-source-of-truth compact goal summary injecting authoritative head prefixes & dt_s."""
        eff_head = head
        if eff_head is None:
            try:
                eff_head = self.ledger.head(self.ledger.snapshot())
            except Exception:
                eff_head = None
        prefixes = list(eff_head.get("prefixes") or ()) if isinstance(eff_head, Mapping) else None
        return wg.compact_goal_state_summary(gs, head_prefixes=prefixes, dt_s=self._resolve_dt_s())

    def _resolve_default_window_s(self, head: Mapping[str, Any], root_info: Mapping[str, Any]) -> tuple[float, float]:
        t0 = float((head.get("start_ref") or {}).get("reference_time_s") or 0.0)
        stop_s = _finite_float(root_info.get("stop_after_reference_s"))
        task_end_s = _finite_float(root_info.get("task_end_reference_s"))
        repair_cfg = self.config.get("repair") if isinstance(self.config.get("repair"), Mapping) else {}
        loop_pol = repair_cfg.get("loop_policy") if isinstance(repair_cfg.get("loop_policy"), Mapping) else {}
        cfg_span = _finite_float(
            repair_cfg.get("default_window_s")
            or self.config.get("default_window_s")
            or loop_pol.get("window_span_s")
        )
        default_span = float(cfg_span) if (cfg_span is not None and cfg_span > 0.0) else 1.0
        horizon_cap = stop_s if (stop_s is not None and (task_end_s is None or stop_s <= task_end_s)) else task_end_s
        if horizon_cap is not None and horizon_cap > t0:
            t1_cfg = min(horizon_cap, t0 + default_span)
        elif horizon_cap is not None:
            t1_cfg = t0
        else:
            t1_cfg = t0 + default_span
        return (t0, float(t1_cfg))

    def _bind_context_ext(self, ctx: Any) -> None:
        """Bind per-context immutable ctx.ext and ctx.skills inside Pass 2 extension safe_builtins (empty by default, digest-verified if configured)."""
        from workbench.research_ext import bind_empty_extension_registry, bind_research_extension_bundle
        from workbench.research_skills import bind_empty_skills_registry, bind_research_skills_bundle
        from workbench.sandbox import make_extension_safe_builtins

        ext_bundle_dir = getattr(self, "_research_ext_bundle_dir", None)
        ext_bundle_dig = getattr(self, "_research_ext_bundle_digest", None)
        if ext_bundle_dir and ext_bundle_dig:
            bind_research_extension_bundle(
                ctx,
                bundle_dir=ext_bundle_dir,
                expected_bundle_digest=str(ext_bundle_dig),
                enforce_ast_audit=True,
                restricted_builtins=make_extension_safe_builtins(lambda _s: None),
            )
            # Fail-closed parity with _worker.py: unconditionally audit bundle_dir (including malformed
            # non-dir `skills` files, symlinks, A1_CARD.json, and non-code smuggling files); returns an
            # empty read-only SkillsRegistryProxy cleanly when no skills/ directory exists.
            bind_research_skills_bundle(
                ctx,
                bundle_dir=ext_bundle_dir,
                enforce_audit=True,
            )
        else:
            bind_empty_extension_registry(ctx)
            bind_empty_skills_registry(ctx)

    def _ensure_workbench_context(
        self,
        params: Mapping[str, Any],
        *,
        goal_adapter: GoalAdapter,
    ) -> tuple[Any, str, tuple[float, float]]:
        from workbench.context import WorkbenchContext

        snap = self.ledger.snapshot()
        head = self.ledger.head(snap)
        head_rev = int(head["revision"])
        ledger_rev = self.ledger.revision(snap)
        model, scene = self._load_model_and_scene()
        root_info = self._resolve_goal_root_info()
        pc = (self.config.get("repair") or {}).get("phase_contract") or self.config.get("phase_contract")
        if not isinstance(pc, Mapping) and scene is not None:
            cc = getattr(scene, "coupling_contract", None)
            if isinstance(cc, Mapping) and isinstance(cc.get("phase_interaction_contract"), Mapping):
                pc = cc["phase_interaction_contract"]

        if isinstance(params.get("window_s"), (list, tuple)) and len(params["window_s"]) == 2:
            win_s = (float(params["window_s"][0]), float(params["window_s"][1]))
        else:
            win_s = self._resolve_default_window_s(head, root_info)

        base_source = str(params.get("base_source") or "pass1_ref")
        start_ckpt = str(params.get("start_checkpoint_artifact_id") or "").strip() or None
        start_state_vec, start_state_digest = self._resolve_start_state_for_head(
            head, start_checkpoint_artifact_id=start_ckpt
        )
        committed_hist = list(head.get("prefixes") or ())
        budget_summary = self.ledger.remaining(state=snap)
        head_preview = {
            "revision": head_rev,
            "start_ref": copy.deepcopy(head.get("start_ref") or {}),
            "branch_id": head.get("branch_id"),
            "episode_id": params.get("episode_id"),
            "start_checkpoint_artifact_id": start_ckpt,
            "extra_independent_joints": list(params.get("extra_independent_joints") or ()),
            "knot_times_s": list(params.get("knot_times_s") or ()),
        }

        head_step = int((head.get("start_ref") or {}).get("native_step") or 0)
        scene_factory, worker_eval_fn = (
            self._build_contract_eval_hooks(
                start_state_vec=start_state_vec,
                head_step=head_step,
                win_s=win_s,
            )
            if scene is not None
            else (None, None)
        )

        sig = (
            head_rev,
            ledger_rev,
            win_s,
            base_source,
            start_state_digest,
            str(params.get("episode_id") or ""),
            tuple(params.get("extra_independent_joints") or ()),
            tuple(params.get("knot_times_s") or ()),
            str(getattr(self, "_research_ext_bundle_dir", "") or ""),
            str(getattr(self, "_research_ext_bundle_digest", "") or ""),
        )

        from .opening_baseline import build_opening_summary

        opening_summary_doc = build_opening_summary(
            self,
            scene=scene,
            model=model,
            phase_contract=pc if isinstance(pc, Mapping) else None,
            root_info=root_info,
            head=head,
            start_state_digest=start_state_digest,
            window_s=win_s,
        )

        if isinstance(self._runtime_cache, WorkbenchContext) and self._runtime_cache_sig is None:
            ctx = self._runtime_cache
            if callable(getattr(ctx, "refresh_runtime_state", None)):
                ctx.refresh_runtime_state(
                    initial_state=start_state_vec,
                    window_s=win_s,
                    start_state_digest=start_state_digest,
                    committed_history=committed_hist,
                    head_preview=head_preview,
                    budget_summary=budget_summary,
                    anchored_end_s=win_s[1],
                    worker_eval_fn=worker_eval_fn,
                )
            ctx._base_source = base_source
            if getattr(ctx, "_goal_accessor", None) is not None:
                ctx._goal_accessor._adapter = goal_adapter
            if callable(getattr(ctx, "set_opening_summary", None)):
                ctx.set_opening_summary(opening_summary_doc)
            self._bind_context_ext(ctx)
            self._runtime_cache_sig = sig
            return ctx, start_state_digest, win_s

        if isinstance(self._runtime_cache, WorkbenchContext) and self._runtime_cache_sig == sig:
            ctx = self._runtime_cache
            if getattr(ctx, "_goal_accessor", None) is not None:
                ctx._goal_accessor._adapter = goal_adapter
            if callable(getattr(ctx, "set_opening_summary", None)):
                ctx.set_opening_summary(opening_summary_doc)
            return ctx, start_state_digest, win_s

        if self._runtime_cache is not None:
            old_close = getattr(self._runtime_cache, "close", None)
            self._runtime_cache = None
            self._runtime_cache_sig = None
            if callable(old_close):
                old_close()

        ref_tracks: dict[str, Any] | None = None
        video_ref_tracks: dict[str, Any] | None = None
        rgb_resolver: Callable[[float], Any] | None = None
        staged_snapshot_resolver: Callable[[float], Mapping[str, Any] | None] | None = None
        camera_track: Mapping[str, Any] | None = None
        if scene is not None:
            from .pass1_loader import load_pass1_tracks_from_scene, load_video_tracks_from_scene

            ref_tracks = load_pass1_tracks_from_scene(scene) or None
            video_ref_tracks = load_video_tracks_from_scene(scene) or None
            sources = self._scene_sources or self._resolve_scene_sources()
            if sources is not None:
                clip_dir, cfg_p, ref_p = Path(sources[0]), Path(sources[1]), Path(sources[2])
                rgb_resolver = self._build_rgb_resolver(clip_dir, cfg_p)
                staged_snapshot_resolver = self._build_staged_snapshot_resolver(scene, clip_dir, ref_p)
                try:
                    from library.review_triptych import _try_load_camera_track

                    camera_track = _try_load_camera_track(clip_dir, cfg_p)
                except Exception:
                    camera_track = None

        ctx = WorkbenchContext(
            model=model,
            scene=scene,
            workspace_root=self.root,
            batch_root=self.root / "repair" / "workbench_batches",
            render_dir=self.root / "outputs" / "renders",
            window_s=win_s,
            base_source=base_source,
            phase_contract=pc if isinstance(pc, Mapping) else None,
            ref_tracks=ref_tracks,
            staged_ref_tracks=ref_tracks,
            video_ref_tracks=video_ref_tracks,
            goal_adapter=goal_adapter,
            committed_history=committed_hist,
            head_preview=head_preview,
            budget_summary=budget_summary,
            start_state=start_state_vec,
            start_state_digest=start_state_digest,
            scene_factory=scene_factory,
            worker_eval_fn=worker_eval_fn,
            native_pool_getter=(lambda: self.daemon.native_pool) if self.daemon is not None else None,
            rgb_resolver=rgb_resolver,
            staged_snapshot_resolver=staged_snapshot_resolver,
            camera_track=camera_track,
        )
        ctx.set_opening_summary(opening_summary_doc)
        self._bind_context_ext(ctx)
        self._runtime_cache = ctx
        self._runtime_cache_sig = sig
        return ctx, start_state_digest, win_s

    def _call_python(self, params: dict[str, Any], call_id: str) -> dict[str, Any]:
        from workbench.context import run_workbench_python
        from workbench.timing import StageTimer, append_timing_jsonl

        host_timer = StageTimer(
            expected_stages=(
                "ensure_context_s",
                "run_python_s",
                "ingest_evidence_s",
                "serialize_and_publish_s",
            ),
        )
        out_dir = self.root / "outputs" / f"py_{hashlib.sha256(call_id.encode('utf-8')).hexdigest()[:24]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        bview = self.budget_balance_view()
        goal_adapter = GoalAdapter(self)
        had_model_before = self._model_cache is not None
        prev_ctx_before = self._runtime_cache

        ctx: Any = None
        start_state_digest = ""
        win_s: tuple[float, float] | None = None
        cold_start_model = not had_model_before
        cold_start_context = False
        workbench_ops: dict[str, Any] | None = None
        head: Mapping[str, Any] = {}
        ingested: Any = None
        res: dict[str, Any] = {}
        report_ref: Mapping[str, Any] = {}
        raised_exc: BaseException | None = None
        timing_logged = False
        host_timing_doc: dict[str, Any] | None = None
        timing_log_path = self.root / "repair" / "timing" / "PYTHON_TIMING.jsonl"

        def _flush_timing_archive(*, status_override: str | None = None, error_type: str | None = None) -> dict[str, Any]:
            nonlocal timing_logged, workbench_ops, host_timing_doc
            if timing_logged and host_timing_doc is not None:
                return host_timing_doc
            if workbench_ops is None and ctx is not None and callable(getattr(ctx, "_consume_op_timing", None)):
                try:
                    workbench_ops = ctx._consume_op_timing()
                except Exception:
                    workbench_ops = None
            b_refs = list((workbench_ops or {}).get("batch_refs") or ())
            if isinstance(ingested, Mapping):
                raw_brefs = ingested.get("batch_refs")
                if isinstance(raw_brefs, Sequence) and not isinstance(raw_brefs, (str, bytes)):
                    for br_item in raw_brefs:
                        br_s = str(br_item or "").strip()
                        if br_s and br_s not in b_refs:
                            b_refs.append(br_s)
                raw_batches = ingested.get("batches")
                if isinstance(raw_batches, Sequence) and not isinstance(raw_batches, (str, bytes)):
                    for b_item in raw_batches:
                        if isinstance(b_item, Mapping) and b_item.get("batch_ref"):
                            br_s = str(b_item["batch_ref"])
                            if br_s not in b_refs:
                                b_refs.append(br_s)
            if workbench_ops is not None:
                host_timer.set_child("workbench_ops", workbench_ops)
            win_out = [float(win_s[0]), float(win_s[1])] if win_s is not None else None
            branch_out = str(head.get("branch_id") or "main") if (isinstance(head, Mapping) and head) else "unknown"
            head_rev_out = int(head["revision"]) if (isinstance(head, Mapping) and head.get("revision") is not None) else None
            eff_status = status_override if status_override is not None else str(res.get("status") or "ok")
            meta_kwargs: dict[str, Any] = dict(
                call_type="python",
                call_id=call_id,
                task_id=self.task_id,
                run_id=self.run_id,
                release_id=self.release_id,
                head_revision=head_rev_out,
                branch_id=branch_out,
                window_s=win_out,
                start_state_digest=start_state_digest or None,
                batch_refs=b_refs,
                render_calls=int((workbench_ops or {}).get("render_calls") or 0),
                cold_start=bool(cold_start_model or cold_start_context),
                cold_start_model=bool(cold_start_model),
                cold_start_context=bool(cold_start_context),
                status=eff_status,
                result_artifact_id=str(report_ref.get("artifact_id") or "") or None,
            )
            if error_type is not None:
                meta_kwargs["error_type"] = error_type
            host_timer.set_meta(**meta_kwargs)
            host_timing_doc = host_timer.finish()
            timing_logged = True
            try:
                append_timing_jsonl(
                    timing_log_path,
                    {
                        "timestamp_s": round(time.time(), 3),
                        "call_id": call_id,
                        "call_type": "python",
                        "branch_id": branch_out,
                        "window_s": win_out,
                        "batch_refs": b_refs,
                        **host_timing_doc,
                    },
                )
            except (OSError, TypeError, ValueError):
                pass
            return host_timing_doc

        try:
            with host_timer.stage("ensure_context_s"):
                ctx, start_state_digest, win_s = self._ensure_workbench_context(params, goal_adapter=goal_adapter)
            cold_start_context = ctx is not prev_ctx_before

            has_show_dicts = isinstance(getattr(ctx, "_show_receipts", None), list)
            before_batches = len(getattr(ctx, "_batch_history", ()) or ())
            before_receipts = len(ctx._show_receipts) if has_show_dicts else len(getattr(ctx, "_receipts", ()) or ())
            before_full_receipts = len(getattr(ctx, "_receipts", ()) or ())
            before_diffs = len(getattr(ctx, "_contact_diff_receipts", ()) or ())

            # P1-2 fix: trusted host resets private op timing directly (untrusted code calling begin_evidence_window cannot wipe it!)
            if callable(getattr(ctx, "_reset_op_timing", None)):
                ctx._reset_op_timing()
            if callable(getattr(ctx, "begin_evidence_window", None)):
                before_batch_seq, before_receipt_seq, before_diff_seq = ctx.begin_evidence_window()
            else:
                before_batch_seq = getattr(ctx, "_batch_seq", None)
                before_receipt_seq = getattr(ctx, "_receipt_seq", None)
                before_diff_seq = getattr(ctx, "_contact_diff_seq", None)

            timeout_s = float(params["timeout_s"]) if params.get("timeout_s") is not None else 30.0
            extra_globals = {
                "base_source": str(params.get("base_source") or "pass1_ref"),
                "window_s": [float(win_s[0]), float(win_s[1])],
            }
            if params.get("episode_id"):
                extra_globals["episode_id"] = str(params["episode_id"])
            if params.get("extra_independent_joints") is not None:
                extra_globals["extra_independent_joints"] = list(params["extra_independent_joints"])
            if params.get("knot_times_s") is not None:
                extra_globals["knot_times_s"] = [float(t) for t in params["knot_times_s"]]

            try:
                with host_timer.stage("run_python_s"):
                    res = run_workbench_python(
                        str(params.get("code") or ""),
                        ctx=ctx,
                        timeout_s=timeout_s,
                        extra_globals=extra_globals,
                    )

                with host_timer.stage("ingest_evidence_s"):
                    snap = self.ledger.snapshot()
                    head = self.ledger.head(snap)
                    ingested = ingest_workbench_python_evidence(
                        self,
                        ctx,
                        head_rev=int(head["revision"]),
                        start_state_digest=start_state_digest,
                        before_batches=before_batches,
                        before_receipts=before_receipts,
                        before_diffs=before_diffs,
                        before_batch_seq=before_batch_seq,
                        before_receipt_seq=before_receipt_seq,
                        before_diff_seq=before_diff_seq,
                    )

                    if before_receipt_seq is not None and callable(getattr(ctx, "receipts_since", None)):
                        full_receipts = list(ctx.receipts_since(before_receipt_seq))
                    else:
                        raw_full = list(getattr(ctx, "_receipts", ()) or ())
                        if before_receipt_seq is not None and any(getattr(r, "receipt_seq", None) is not None for r in raw_full):
                            full_receipts = [
                                r for r in raw_full
                                if getattr(r, "receipt_seq", None) is not None and int(r.receipt_seq) >= int(before_receipt_seq)
                            ]
                        else:
                            full_receipts = raw_full[before_full_receipts:]
                    if not full_receipts and has_show_dicts:
                        full_receipts = list(ctx._show_receipts)[before_receipts:]
                    new_receipts = full_receipts
                    if callable(getattr(ctx, "_consume_op_timing", None)):
                        workbench_ops = ctx._consume_op_timing()
            finally:
                if callable(getattr(ctx, "end_evidence_window", None)):
                    ctx.end_evidence_window()

            with host_timer.stage("serialize_and_publish_s"):
                budget_line = compact_budget_line(bview)
                raw_parts = []
                if res.get("stdout"):
                    raw_parts.append(str(res["stdout"]).rstrip("\n"))
                if res.get("tail_repr") is not None and str(res["tail_repr"]).strip():
                    raw_parts.append(str(res["tail_repr"]))
                if res.get("error"):
                    raw_parts.append(f"[error] {res['error']}")
                # Snapshot per batch before another call (or load_batch) can replace the CID lookup.
                # Attach after tag deduplication so multiple [eval] lines survive in call order.
                batches = (ctx.batches_since(before_batch_seq)
                           if before_batch_seq is not None and callable(getattr(ctx, "batches_since", None))
                           else list(getattr(ctx, "_batch_history", ()))[before_batches:])
                eval_lines = [b["eval_summary"] for b in batches if isinstance(b, Mapping) and b.get("eval_summary")]
                dedup_text = deduplicate_stdout_footers("\n".join(raw_parts), budget_line=budget_line)
                if eval_lines:
                    dedup_text += "\n".join(eval_lines) + "\n"

                content_blocks: list[dict[str, Any]] = []
                image_details: list[dict[str, Any]] = []
                for rec in new_receipts:
                    is_map = isinstance(rec, Mapping)
                    raw_chunks = rec.get("wire_chunks") if is_map else getattr(rec, "wire_chunks", None)
                    wire_b64 = rec.get("wire_b64") if is_map else getattr(rec, "wire_b64", None)
                    if isinstance(raw_chunks, Sequence) and len(raw_chunks) > 0:
                        chunks_iter = [dict(ch) for ch in raw_chunks if isinstance(ch, Mapping) and str(ch.get("wire_b64") or "").strip()]
                    elif isinstance(wire_b64, str) and wire_b64.strip():
                        chunks_iter = [{
                            "wire_b64": wire_b64,
                            "wire_mime_type": str((rec.get("wire_mime_type") if is_map else getattr(rec, "wire_mime_type", None)) or "image/jpeg"),
                            "wire_bytes": rec.get("wire_bytes") if is_map else getattr(rec, "wire_bytes", None),
                            "times_s": list((rec.get("times_s") if is_map else getattr(rec, "times_s", ())) or ()),
                        }]
                    else:
                        continue
                    if not chunks_iter:
                        continue
                    aid = str((rec.get("artifact_id") if is_map else getattr(rec, "artifact_id", None)) or "")
                    role = str((rec.get("role") if is_map else getattr(rec, "role", None)) or "compare_sheet")
                    pinned = bool(rec.get("pinned") if is_map else getattr(rec, "pinned", False))
                    render_ms = rec.get("render_ms") if is_map else getattr(rec, "render_ms", None)
                    png_bytes = rec.get("png_bytes") if is_map else getattr(rec, "png_bytes", None)
                    views_raw = (rec.get("views") if is_map else getattr(rec, "views", ())) or ()
                    views_str = ",".join(str(v) for v in views_raw) if views_raw else "unknown"
                    three_way = rec.get("is_three_way_complete") if is_map else getattr(rec, "is_three_way_complete", None)
                    path_str = str((rec.get("path") if is_map else getattr(rec, "path", "")) or "")
                    clear_txt = str((rec.get("clearances_text") if is_map else getattr(rec, "clearances_text", "")) or "")
                    summary_str = clear_txt.strip() or f"views={views_str}"
                    n_chunks = len(chunks_iter)

                    for c_idx, ch in enumerate(chunks_iter):
                        c_b64 = str(ch["wire_b64"])
                        c_mime = str(ch.get("wire_mime_type") or "image/jpeg")
                        c_bytes = ch.get("wire_bytes")
                        c_times = [float(t) for t in (ch.get("times_s") or ())]
                        time_str = ",".join(f"{t:.3f}" for t in c_times) if c_times else "none"
                        chunk_aid = aid if n_chunks == 1 else f"{aid}#part{c_idx + 1}of{n_chunks}"
                        chunk_tag = f" chunk={c_idx + 1}/{n_chunks}" if n_chunks > 1 else ""
                        hdr_line = (
                            f"artifact_id={chunk_aid} role={role} pinned={'true' if pinned else 'false'} "
                            f"time_s={time_str} render_ms={render_ms} png_bytes={png_bytes} wire_bytes={c_bytes} "
                            f"views={views_str} three_way={three_way}{chunk_tag}"
                        )
                        content_blocks.append({"type": "text", "text": hdr_line})
                        content_blocks.append({"type": "image", "mimeType": c_mime, "data": c_b64})
                        image_details.append({
                            "artifact_id": chunk_aid,
                            "role": role,
                            "pinned": pinned,
                            "time_s": c_times,
                            "origin": "show",
                            "png_bytes": png_bytes,
                            "wire_bytes": c_bytes,
                            "mime_type": c_mime,
                            "render_ms": render_ms,
                            "summary": summary_str,
                            "path": path_str,
                            "is_three_way_complete": three_way,
                        })

                # Compact workbench snapshot for epoch-archive continuity (zero mid-epoch KV-cache cost).
                ws_defs: list[str] = []
                ws_keys: list[str] = []
                ws_obj = getattr(ctx, "workspace", None)
                if ws_obj is not None and callable(getattr(ws_obj, "summary", None)):
                    try:
                        ws_sum = ws_obj.summary()
                        ws_defs = [str(d) for d in (ws_sum.get("defs") or ())[:24]]
                        ws_keys = [str(k) for k in (ws_sum.get("keys") or ())[:24]]
                    except Exception:
                        ws_defs, ws_keys = [], []
                best_cand_snap: dict[str, Any] | None = None
                rollouts = list((getattr(ctx, "_rollouts_by_cid", {}) or {}).values())
                if rollouts:
                    def _opt_float(val: Any, default: float) -> float:
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                            return float(val)
                        return default

                    best_r = max(
                        rollouts,
                        key=lambda r: (
                            1 if bool(getattr(r, "qualified", False)) else 0,
                            _opt_float(getattr(r, "max_valid_time_s", None), -1.0),
                            -_opt_float(getattr(r, "wrist_pos_drift_mm", None), 1e9),
                        ),
                    )
                    best_cand_snap = {
                        "batch_ref": str(getattr(best_r, "batch_ref", "") or ""),
                        "cid": str(getattr(best_r, "cid", "") or ""),
                        "qualified": bool(getattr(best_r, "qualified", False)),
                        "max_valid_time_s": getattr(best_r, "max_valid_time_s", None),
                        "wrist_pos_drift_mm": getattr(best_r, "wrist_pos_drift_mm", None),
                    }
                workbench_snapshot: dict[str, Any] | None = None
                if ws_defs or ws_keys or best_cand_snap:
                    workbench_snapshot = {
                        "workspace_defs": ws_defs,
                        "workspace_keys": ws_keys,
                        "best_candidate": best_cand_snap,
                    }

                report_payload = {
                    "schema": "trajectory.workbench_v2_result.v1",
                    "call_id": call_id,
                    "status": str(res.get("status") or "ok"),
                    "head_revision": int(head["revision"]),
                    "start_state_digest": start_state_digest,
                    "window_s": [float(win_s[0]), float(win_s[1])],
                    "base_source": str(params.get("base_source") or "pass1_ref"),
                    "artifacts": list(res.get("artifacts") or ()),
                    "ingested_evidence": ingested,
                    "stdout": dedup_text,
                    "wall_s": res.get("wall_s"),
                }
                report_ref = publish_artifact(self, report_payload, "workbench_python", origin="python")
                guarded_text = _guard_abnormal_tool_stdout(dedup_text, artifact_id=str(report_ref.get("artifact_id") or ""))
                content_blocks.insert(0, {"type": "text", "text": guarded_text})

            done_timing = _flush_timing_archive()
            details_doc: dict[str, Any] = {
                "schema": "trajectory.workbench_v2_result.v1",
                "status": res.get("status", "ok"),
                "error": res.get("error"),
                "result_artifact_id": report_ref["artifact_id"],
                "start_state_digest": start_state_digest,
                "window_s": [float(win_s[0]), float(win_s[1])],
                "head_revision": int(head["revision"]),
                "artifacts": list(res.get("artifacts") or ()),
                "ingested_evidence": ingested,
                "images": image_details,
                "wall_s": res.get("wall_s"),
                "host_total_wall_s": done_timing["total_wall_s"],
                "timing_log_path": str(timing_log_path),
                "output_dir": str(out_dir),
                "prediction_only": True,
                "execution_head_mutated": False,
                **({"workbench_snapshot": workbench_snapshot} if workbench_snapshot is not None else {}),
            }
            if len(image_details) == 1 and image_details[0]["artifact_id"]:
                details_doc["artifact_id"] = image_details[0]["artifact_id"]

            return {
                "content": content_blocks,
                "details": details_doc,
                "isError": str(res.get("status") or "ok") != "ok",
            }
        except BaseException as exc:
            raised_exc = exc
            raise
        finally:
            if not timing_logged:
                _flush_timing_archive(
                    status_override="exception",
                    error_type=type(raised_exc).__name__ if raised_exc is not None else "unknown",
                )


__all__ = [
    "COMPACT_COMMIT_RECEIPT_MAX_BYTES",
    "DomainDaemon",
    "DomainTools",
    "GoalAdapter",
    "catalog",
    "deduplicate_stdout_footers",
    "resolve_release_metadata",
]
