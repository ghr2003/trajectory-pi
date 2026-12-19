"""Crash-safe SQLite WAL ledger, immutable artifact publisher, execution head, and durable budget."""
from __future__ import annotations

from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import core  # noqa: F401  (ensures trajectory_protocol federated shim is active)
from trajectory_protocol.bindings import canonical, digest, file_digest
from trajectory_protocol.errors import ProtocolError, require
from trajectory_protocol.validation import strict_loads


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def publish_immutable(path: Path | str, value: bytes | Mapping[str, Any] | Sequence[Any]) -> Path:
    """Publish immutable bytes/JSON crash-safely via temp file + fsync + os.link/replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, (bytes, bytearray)) else canonical(value)
    if target.exists():
        require(target.read_bytes() == raw, "binding_mismatch", f"Immutable output already differs: {target}")
        return target
    fd, temp_name = tempfile.mkstemp(prefix=".pending-", dir=str(target.parent))
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(temp_path, target)
        except FileExistsError:
            require(target.read_bytes() == raw, "binding_mismatch", f"Concurrent immutable output differs: {target}")
        dir_fd = os.open(str(target.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
    return target


def read_strict_json(path: Path | str) -> Any:
    return strict_loads(Path(path).read_text(encoding="utf-8"))


def publish_artifact(
    tools: Any,
    value: Mapping[str, Any] | Sequence[Any],
    kind: str,
    dependencies: Sequence[str] = (),
    origin: str = "unknown",
) -> dict[str, Any]:
    """Persist an immutable JSON artifact under `<root>/repair/artifacts/<kind>/` and register it."""
    payload = canonical(value)
    sha256 = hashlib.sha256(payload).hexdigest()
    path = Path(tools.root) / "repair" / "artifacts" / str(kind) / f"{sha256}.json"
    publish_immutable(path, payload)
    schema_name = value.get("schema") if isinstance(value, Mapping) else None
    aid = tools.register(
        path,
        origin,
        dependencies=list(dependencies),
        metadata={"schema": schema_name, "repair": True},
    )
    require(file_digest(path) == sha256, "binding_mismatch", "Immutable artifact changed while registering")
    return {
        "artifact_id": aid,
        "sha256": sha256,
        "schema": schema_name or str(kind),
        "path": str(path),
    }


def _apply_changes(state: dict[str, Any], changes: Mapping[str, Any]) -> None:
    for category, entries in changes.items():
        if category == "repair_budget_deltas":
            accounts = state.setdefault("repair_budget_accounts", {})
            for aid, delta in entries.items():
                account = accounts.setdefault(aid, {})
                if "revision" in delta:
                    account["revision"] = delta["revision"]
                if "usage_bound_breached" in delta:
                    account["usage_bound_breached"] = delta["usage_bound_breached"]
                if "consumed" in delta:
                    account["consumed"] = copy.deepcopy(delta["consumed"])
                if "consumed_delta" in delta:
                    consumed = account.setdefault("consumed", {})
                    for meter, amount in delta["consumed_delta"].items():
                        consumed[meter] = consumed.get(meter, 0) + amount
                if "reservations" in delta:
                    reservations = account.setdefault("reservations", {})
                    for rid, rrow in delta["reservations"].items():
                        reservations[rid] = copy.deepcopy(rrow)
            continue
        if isinstance(entries, Mapping) and isinstance(state.get(category), dict):
            state[category].update(copy.deepcopy(dict(entries)))
        else:
            state[category] = copy.deepcopy(entries)


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, *exc: Any) -> Any:
        try:
            return super().__exit__(*exc)
        finally:
            self.close()


class LedgerStore:
    """Crash-safe SQLite WAL store for Harness task state, artifacts, events, and budgets."""

    def __init__(self, directory: Path | str):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "state.sqlite3"
        self.lock_path = self.directory / ".state.sqlite3.lock"
        self._thread_lock = threading.RLock()
        with self.connect() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    seq INTEGER NOT NULL,
                    state_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    task_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    event_json TEXT NOT NULL,
                    PRIMARY KEY (task_id, seq)
                );
                CREATE TABLE IF NOT EXISTS requests (
                    scope TEXT NOT NULL,
                    id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    PRIMARY KEY (scope, id)
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    task_id TEXT NOT NULL,
                    artifact_id TEXT NOT NULL,
                    artifact_json TEXT NOT NULL,
                    PRIMARY KEY (task_id, artifact_id)
                );
                """
            )

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30.0, factory=_ClosingConnection)

    @contextmanager
    def transaction(self):
        with self._thread_lock:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    with self.connect() as db:
                        db.execute("BEGIN IMMEDIATE")
                        yield db
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def ensure_task(self, task_id: str, *, initial_state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self.transaction() as db:
            row = db.execute("SELECT state_json FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is not None:
                return json.loads(row[0])
            state = copy.deepcopy(dict(initial_state or {}))
            state.setdefault("task_id", task_id)
            state.setdefault("repair_meta", {"revision": 0, "last_event_id": None})
            state.setdefault("repair_heads", {})
            state.setdefault("repair_episodes", {})
            state.setdefault("repair_decisions", {})
            state.setdefault("repair_execution_history", {})
            state.setdefault("repair_rewinds", {})
            state.setdefault("repair_budget_accounts", {})
            state.setdefault("repair_controller_stops", {})
            state.setdefault("repair_baseline_previews", {})
            state.setdefault("repair_events", {})
            state.setdefault("jobs", {})
            db.execute(
                "INSERT INTO tasks (id, revision, seq, state_json) VALUES (?, 0, 0, ?)",
                (task_id, canonical(state).decode("utf-8")),
            )
            return state

    def load(self, task_id: str, *, db: sqlite3.Connection | None = None, include_artifacts: bool = True) -> dict[str, Any]:
        def _read(conn: sqlite3.Connection) -> dict[str, Any]:
            row = conn.execute("SELECT state_json FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return {}
            st = json.loads(row[0])
            if include_artifacts:
                arts = {}
                for aid, ajson in conn.execute(
                    "SELECT artifact_id, artifact_json FROM artifacts WHERE task_id = ?", (task_id,)
                ).fetchall():
                    arts[aid] = json.loads(ajson)
                st["artifacts"] = arts
            return st

        if db is not None:
            return _read(db)
        with self._thread_lock:
            with self.connect() as conn:
                return _read(conn)

    def get_artifact(self, task_id: str, artifact_id: str, db: sqlite3.Connection | None = None) -> dict[str, Any] | None:
        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT artifact_json FROM artifacts WHERE task_id = ? AND artifact_id = ?",
                (task_id, artifact_id),
            ).fetchone()
            return json.loads(row[0]) if row is not None else None

        if db is not None:
            return _read(db)
        with self._thread_lock:
            with self.connect() as conn:
                return _read(conn)

    def put_artifact(self, task_id: str, artifact_id: str, item: Mapping[str, Any], db: sqlite3.Connection | None = None) -> None:
        payload = canonical(item).decode("utf-8")
        if db is not None:
            db.execute(
                "INSERT OR REPLACE INTO artifacts (task_id, artifact_id, artifact_json) VALUES (?, ?, ?)",
                (task_id, artifact_id, payload),
            )
            return
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO artifacts (task_id, artifact_id, artifact_json) VALUES (?, ?, ?)",
                (task_id, artifact_id, payload),
            )

    def retry(self, db: sqlite3.Connection, scope: str, req_id: str, request: Any) -> tuple[str, Any | None]:
        fp = digest(request)
        row = db.execute(
            "SELECT fingerprint, response_json FROM requests WHERE scope = ? AND id = ?",
            (scope, req_id),
        ).fetchone()
        if row is None:
            return fp, None
        old_fp, resp_json = row
        require(old_fp == fp, "idempotency_conflict", f"Request {req_id!r} changed parameters on retry")
        return fp, json.loads(resp_json)

    def remember(self, db: sqlite3.Connection, scope: str, req_id: str, fingerprint: str, response: Any) -> None:
        db.execute(
            "INSERT OR REPLACE INTO requests (scope, id, fingerprint, response_json) VALUES (?, ?, ?, ?)",
            (scope, req_id, fingerprint, canonical(response).decode("utf-8")),
        )

    def commit_changes(
        self,
        db: sqlite3.Connection,
        task_id: str,
        state: dict[str, Any],
        changes: Mapping[str, Any],
        operation: str,
        request_id: str,
    ) -> dict[str, Any]:
        _apply_changes(state, changes)
        row = db.execute("SELECT revision, seq FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            rev, seq = 1, 1
            db.execute(
                "INSERT INTO tasks (id, revision, seq, state_json) VALUES (?, ?, ?, ?)",
                (task_id, rev, seq, canonical(state).decode("utf-8")),
            )
        else:
            rev, seq = int(row[0]) + 1, int(row[1]) + 1
            db.execute(
                "UPDATE tasks SET revision = ?, seq = ?, state_json = ? WHERE id = ?",
                (rev, seq, canonical(state).decode("utf-8"), task_id),
            )
        ev = {"seq": seq, "operation": operation, "request_id": request_id, "time": utc_now()}
        db.execute(
            "INSERT OR REPLACE INTO events (task_id, seq, event_json) VALUES (?, ?, ?)",
            (task_id, seq, canonical(ev).decode("utf-8")),
        )
        return state


# ---------------------------------------------------------------------------
# Budget Account & Views (for ctx.budget & enforcement)
# ---------------------------------------------------------------------------

def _account_finite_usage_bound_breached(account: Mapping[str, Any]) -> bool:
    mode = account.get("mode", "bounded")
    if mode != "meter_only":
        return bool(account.get("usage_bound_breached", False))
    limits = account.get("limits") or {}
    for row in (account.get("reservations") or {}).values():
        if row.get("status") != "settled":
            continue
        if row.get("finite_usage_bound_breached"):
            return True
        upper = row.get("upper_bound") or {}
        measured = row.get("measured_usage") or {}
        for meter, val in measured.items():
            if limits.get(meter) is not None and val > upper.get(meter, 0):
                return True
    return False


def _exceeded_meters(
    limits: Mapping[str, Any],
    consumed: Mapping[str, Any],
    elapsed_s: float,
    elapsed_limit_s: float | None,
) -> list[str]:
    exceeded: list[str] = []
    if elapsed_limit_s is not None and float(elapsed_s) >= float(elapsed_limit_s):
        exceeded.append("max_elapsed_s")
    for meter, limit in (limits or {}).items():
        if limit is None or meter == "max_elapsed_s":
            continue
        if (consumed or {}).get(meter, 0) > limit:
            exceeded.append(meter)
    return sorted(exceeded)


def _depleted_meters(limits: Mapping[str, Any], remaining_map: Mapping[str, Any]) -> list[str]:
    depleted: list[str] = []
    for meter, limit in (limits or {}).items():
        if limit is None or meter == "max_elapsed_s":
            continue
        rem = (remaining_map or {}).get(meter)
        if rem is not None and rem <= 0:
            depleted.append(meter)
    return sorted(depleted)


def budget_control_exhausted(budget: Mapping[str, Any]) -> bool:
    if budget.get("stopped"):
        return True
    elapsed_limit = budget.get("elapsed_limit_s")
    if elapsed_limit is not None and float(budget.get("elapsed_s", 0.0)) >= float(elapsed_limit):
        return True
    if budget.get("mode", "bounded") != "meter_only" and budget.get("usage_bound_breached"):
        return True
    if budget.get("finite_usage_bound_breached"):
        return True
    if budget.get("exceeded_meters"):
        return True
    limits = budget.get("limits") or {}
    consumed = budget.get("consumed") or {}
    for meter, limit in limits.items():
        if limit is None or meter == "max_elapsed_s":
            continue
        if consumed.get(meter, 0) > limit:
            return True
    return False


class BudgetCheckResult(dict):
    """Dict-compatible budget check result whose truthiness reflects `allowed`."""

    def __bool__(self) -> bool:
        return bool(self.get("allowed", False))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class BudgetBalanceView:
    """Read-only view of the durable task budget account (safe for ctx.budget)."""

    __slots__ = ("_read_remaining", "_check_batch")

    def __init__(self, read_remaining: Callable[[], dict[str, Any]], check_batch: Callable[..., dict[str, Any]]):
        self._read_remaining = read_remaining
        self._check_batch = check_batch

    def remaining(self) -> dict[str, Any]:
        return copy.deepcopy(self._read_remaining())

    def limits(self) -> dict[str, Any]:
        return copy.deepcopy(self._read_remaining()["limits"])

    def consumed(self) -> dict[str, Any]:
        return copy.deepcopy(self._read_remaining()["consumed"])

    def elapsed_s(self) -> float:
        return float(self._read_remaining()["elapsed_s"])

    def elapsed_remaining_s(self) -> float | None:
        snap = self._read_remaining()
        lim = snap.get("elapsed_limit_s")
        return None if lim is None else max(0.0, float(lim) - float(snap.get("elapsed_s", 0.0)))

    def is_exhausted(self) -> bool:
        return budget_control_exhausted(self._read_remaining())

    def can_start_batch(
        self,
        *,
        native_verifications: int = 0,
        native_steps: int = 0,
        candidate_steps: int = 0,
        estimated_elapsed_s: float = 0.0,
        upper_bound: Mapping[str, Any] | None = None,
        purpose: str = "search",
    ) -> BudgetCheckResult:
        raw = copy.deepcopy(
            self._check_batch(
                native_verifications=native_verifications,
                native_steps=native_steps,
                candidate_steps=candidate_steps,
                estimated_elapsed_s=estimated_elapsed_s,
                upper_bound=upper_bound,
                purpose=purpose,
            )
        )
        return raw if isinstance(raw, BudgetCheckResult) else BudgetCheckResult(raw)

    def summary(self) -> dict[str, Any]:
        snap = self._read_remaining()
        limits = snap.get("limits") or {}
        consumed = snap.get("consumed") or {}
        rem = snap.get("remaining") or {}
        elapsed_limit = snap.get("elapsed_limit_s")
        elapsed_s = float(snap.get("elapsed_s", 0.0))
        finite_keys = sorted(k for k, v in limits.items() if v is not None)
        return {
            "account_id": snap["account_id"],
            "mode": snap["mode"],
            "initialized": bool(snap.get("initialized", True)),
            "revision": snap["revision"],
            "elapsed_s": elapsed_s,
            "elapsed_limit_s": elapsed_limit,
            "elapsed_remaining_s": None if elapsed_limit is None else max(0.0, float(elapsed_limit) - elapsed_s),
            "finite_limits": {k: limits[k] for k in finite_keys},
            "consumed_finite": {k: consumed.get(k, 0) for k in finite_keys if k != "max_elapsed_s"},
            "remaining_finite": {k: rem.get(k) for k in finite_keys if k != "max_elapsed_s"},
            "exceeded_meters": list(snap.get("exceeded_meters") or ()),
            "depleted_meters": list(snap.get("depleted_meters") or ()),
            "stopped": bool(snap.get("stopped", False)),
            "exhausted": bool(snap.get("exhausted", False)),
        }


def compact_budget_line(balance: BudgetBalanceView | Mapping[str, Any]) -> str:
    """Format one compact single-line remaining budget summary for stdout footers."""
    s = balance.summary() if isinstance(balance, BudgetBalanceView) else dict(balance)
    parts: list[str] = []
    rem = s.get("remaining_finite") or s.get("remaining") or {}
    for k in sorted(rem):
        val = rem[k]
        if val is not None:
            parts.append(f"{k}={int(val) if isinstance(val, int) or float(val).is_integer() else round(float(val), 2)}")
    erem = s.get("elapsed_remaining_s")
    if erem is not None:
        parts.append(f"elapsed_rem_s={float(erem):.1f}")
    if s.get("exhausted"):
        parts.append("exhausted=true")
    return "[budget] " + (" ".join(parts) if parts else f"mode={s.get('mode', 'meter_only')}")


class Ledger:
    """Authoritative transaction & head-revision manager backed by LedgerStore."""

    def __init__(self, tools: Any):
        self.tools = tools

    def snapshot(self) -> dict[str, Any]:
        store = self.tools.store
        state = store.load(self.tools.task_id, include_artifacts=False)
        if not state:
            state = store.ensure_task(self.tools.task_id)
        return state

    @staticmethod
    def revision(state: Mapping[str, Any]) -> int:
        return int((state.get("repair_meta") or {}).get("revision", 0))

    @staticmethod
    def head(state: Mapping[str, Any]) -> dict[str, Any]:
        raw = (state.get("repair_heads") or {}).get("active")
        if raw is None:
            return {
                "revision": 0,
                "start_ref": {"kind": "formal_reset"},
                "prefixes": [],
                "branch_id": "formal",
                "pending_execution": None,
                "tail_command_ref": None,
            }
        return copy.deepcopy(raw)

    def write(
        self,
        key: str,
        operation: str,
        request: Any,
        action: Callable[[dict[str, Any], sqlite3.Connection], tuple[dict[str, Any], dict[str, Any]]],
    ) -> dict[str, Any]:
        store = self.tools.store
        scope = f"{self.tools.task_id}:repair:{operation}"
        with store.transaction() as db:
            fp, cached = store.retry(db, scope, key, request)
            if cached is not None:
                return cached
            state = store.load(self.tools.task_id, db=db, include_artifacts=False)
            if not state:
                state = store.ensure_task(self.tools.task_id)
            changes, result = action(state, db)
            rev = self.revision(state) + 1
            event_id = "repair_evt_" + digest([self.tools.task_id, key])[:24]
            event = {
                "event_id": event_id,
                "ledger_revision": rev,
                "operation": operation,
                "time": utc_now(),
                "request_id": key,
            }
            merged_changes = dict(changes)
            meta_patch = dict(state.get("repair_meta") or {})
            meta_patch.update(revision=rev, last_event_id=event_id)
            merged_changes["repair_meta"] = meta_patch
            merged_changes.setdefault("repair_events", {})[str(rev)] = event
            if changes:
                store.commit_changes(db, self.tools.task_id, state, merged_changes, f"repair.{operation}", key)
            else:
                store.commit_changes(db, self.tools.task_id, state, merged_changes, f"repair.{operation}", key)
            out = copy.deepcopy(result)
            out.update(ledger_revision=rev, event_id=event_id, expected_previous_revision=rev - 1)
            store.remember(db, scope, key, fp, out)
            return out

    def retry(self, key: str, operation: str, request: Any) -> dict[str, Any] | None:
        store = self.tools.store
        scope = f"{self.tools.task_id}:repair:{operation}"
        with store.connect() as db:
            _, cached = store.retry(db, scope, key, request)
            return cached

    def check_head(self, state: Mapping[str, Any], expected_revision: int) -> dict[str, Any]:
        head = self.head(state)
        require(
            head["revision"] == expected_revision,
            "stale_head",
            "Execution head changed",
            bound_inputs={"actual_head_revision": head["revision"]},
        )
        return head

    def _budget_policy(self) -> tuple[str, str, dict[str, Any]]:
        cfg = (self.tools.config or {}).get("repair", {})
        policy = cfg.get("budget_account")
        if policy is None:
            # Explicit unconfigured meter_only fallback (zero arbitrary numeric caps).
            fallback = {
                "account_id": f"meter_only:{self.tools.task_id}",
                "mode": "meter_only",
                "limits": {},
            }
            return fallback["account_id"], digest(fallback), fallback
        require(
            isinstance(policy, dict) and policy.get("account_id") and isinstance(policy.get("limits"), dict),
            "resolve_needed",
            "Invalid repair.budget_account configuration",
        )
        limits = policy["limits"]
        mode = policy.get("mode", "bounded")
        require(mode in ("bounded", "meter_only"), "schema_mismatch", "Unknown budget accounting mode")
        require(
            all(
                (v is None and mode == "meter_only")
                or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0)
                for v in limits.values()
            ),
            "schema_mismatch",
            "Budget limits must be finite nonnegative values, or null under explicit meter_only",
        )
        return str(policy["account_id"]), digest(policy), policy

    def budget_account(self, *, state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        aid, policy_digest, policy = self._budget_policy()
        limits = policy["limits"]
        mode = policy.get("mode", "bounded")
        existing = (self.snapshot() if state is None else state).get("repair_budget_accounts", {}).get(aid)
        if existing is not None:
            require(existing["policy_digest"] == policy_digest, "binding_mismatch", "Frozen budget account policy changed")
            return existing
        require(state is None, "binding_mismatch", "Control poll requires an initialized budget account")

        def _initialize(cur: dict[str, Any], db: sqlite3.Connection) -> tuple[dict[str, Any], dict[str, Any]]:
            old = cur.get("repair_budget_accounts", {}).get(aid)
            if old:
                require(old["policy_digest"] == policy_digest, "binding_mismatch", "Frozen budget account policy changed")
                return {}, old
            carry = policy.get("initial_consumed", {})
            account = {
                "schema": "trajectory.budget_account.v1",
                "account_id": aid,
                "mode": mode,
                "policy_digest": policy_digest,
                "limits": copy.deepcopy(limits),
                "consumed": {k: carry.get(k, 0) for k in limits},
                "reservations": {},
                "revision": 0,
                "started_unix_s": time.time(),
            }
            return {"repair_budget_accounts": {aid: account}}, account

        self.write(f"budget-init:{aid}", "budget.initialize", policy, _initialize)
        account = self.snapshot()["repair_budget_accounts"][aid]
        require(account["policy_digest"] == policy_digest, "binding_mismatch", "Frozen budget account changed")
        return account

    def reserve(
        self,
        operation_id: str,
        upper_bound: Mapping[str, Any],
        expected_revision: int | None = None,
        *,
        purpose: str = "search",
        owner: Any = None,
    ) -> dict[str, Any]:
        aid, _, policy = self._budget_policy()
        self.budget_account()
        require(
            all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
                for v in upper_bound.values()
            ),
            "schema_mismatch",
            "Invalid reservation upper bound",
        )
        rid = digest([aid, operation_id])
        request = {
            "account_id": aid,
            "operation_id": operation_id,
            "upper_bound": dict(upper_bound),
            "expected_revision": expected_revision,
            "purpose": purpose,
            "owner": owner,
        }

        def _change(cur: dict[str, Any], db: sqlite3.Connection) -> tuple[dict[str, Any], dict[str, Any]]:
            account = cur["repair_budget_accounts"][aid]
            prior = account["reservations"].get(rid)
            if prior:
                require(prior["upper_bound"] == dict(upper_bound), "idempotency_conflict", "Invocation reservation changed")
                return {}, prior
            require(
                aid not in cur.get("repair_controller_stops", {}),
                "budget_exhausted",
                "Controller budget stop has closed the account to new reservations",
                meter="controller_stop",
            )
            require(
                expected_revision is None or account["revision"] == expected_revision,
                "stale_revision",
                "Budget revision changed",
            )
            finite_breached = _account_finite_usage_bound_breached(account)
            require(
                (account.get("mode", "bounded") == "meter_only" and not finite_breached)
                or not account.get("usage_bound_breached"),
                "budget_exhausted",
                "Provider exceeded its reservation; further computation is stopped",
                meter="usage_bound_breached",
            )
            if account["limits"]:
                require(
                    set(upper_bound) <= set(account["limits"]),
                    "schema_mismatch",
                    "Invocation requests an undeclared budget meter",
                )
            elapsed = max(0.0, time.time() - account["started_unix_s"])
            if account["limits"].get("max_elapsed_s") is not None:
                require(
                    elapsed < account["limits"]["max_elapsed_s"],
                    "budget_exhausted",
                    "Task elapsed-time limit reached",
                    meter="max_elapsed_s",
                )
            replay_reserved = policy.get("final_replay_native_steps_reserved", 0)
            for meter, limit in account["limits"].items():
                if limit is None or meter == "max_elapsed_s":
                    continue
                outstanding = sum(
                    r["upper_bound"].get(meter, 0)
                    for r in account["reservations"].values()
                    if r["status"] in ("reserved", "started")
                )
                protected = replay_reserved if meter == "native_steps" and upper_bound.get(meter, 0) > 0 and purpose != "replay" else 0
                requested = upper_bound.get(meter, 0)
                require(
                    account["consumed"].get(meter, 0) + outstanding + requested + protected <= limit,
                    "budget_exhausted",
                    "Task budget would be exceeded",
                    meter=meter,
                )
            row = {
                "reservation_id": rid,
                "operation_id": operation_id,
                "upper_bound": copy.deepcopy(dict(upper_bound)),
                "status": "reserved",
                "account_id": aid,
                "purpose": purpose,
                "owner": copy.deepcopy(owner),
            }
            delta = {"revision": account["revision"] + 1, "reservations": {rid: row}}
            return {"repair_budget_deltas": {aid: delta}}, row

        return self.write(f"budget-reserve:{rid}", "budget.reserve", request, _change)

    def budget_started(self, reservation: Mapping[str, Any]) -> dict[str, Any]:
        aid = reservation["account_id"]
        rid = reservation["reservation_id"]

        def _change(cur: dict[str, Any], db: sqlite3.Connection) -> tuple[dict[str, Any], dict[str, Any]]:
            account = cur["repair_budget_accounts"][aid]
            row = copy.deepcopy(account["reservations"][rid])
            require(row["status"] == "reserved", "idempotency_conflict", "Invocation already started or settled")
            row["status"] = "started"
            delta = {"revision": account["revision"] + 1, "reservations": {rid: row}}
            return {"repair_budget_deltas": {aid: delta}}, row

        return self.write(f"budget-start:{rid}", "budget.started", {"reservation_id": rid}, _change)

    def settle(
        self,
        reservation: Mapping[str, Any],
        measured_usage: Mapping[str, Any],
        evidence_ref: Any,
        *,
        usage_uncertain: bool = False,
    ) -> dict[str, Any]:
        aid = reservation["account_id"]
        rid = reservation["reservation_id"]
        require(
            all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
                for v in measured_usage.values()
            ),
            "schema_mismatch",
            "Invalid measured usage",
        )
        request = {
            "reservation_id": rid,
            "measured_usage": dict(measured_usage),
            "evidence_ref": evidence_ref,
            "usage_uncertain": usage_uncertain,
        }

        def _change(cur: dict[str, Any], db: sqlite3.Connection) -> tuple[dict[str, Any], dict[str, Any]]:
            account = cur["repair_budget_accounts"][aid]
            row = copy.deepcopy(account["reservations"][rid])
            require(row["status"] in ("reserved", "started"), "idempotency_conflict", "Reservation already settled")
            if row["upper_bound"]:
                require(set(measured_usage) <= set(row["upper_bound"]), "binding_mismatch", "Undeclared meters")
            row.update(status="settled", **request)
            breached = [k for k, v in measured_usage.items() if k in row["upper_bound"] and v > row["upper_bound"][k]]
            if any(account["limits"].get(k) is not None for k in breached):
                row["finite_usage_bound_breached"] = True
            delta: dict[str, Any] = {"revision": account["revision"] + 1, "reservations": {rid: row}}
            if breached:
                delta["usage_bound_breached"] = True
            if measured_usage:
                delta["consumed_delta"] = dict(measured_usage)
            return {"repair_budget_deltas": {aid: delta}}, row

        return self.write(f"budget-settle:{rid}", "budget.settle", request, _change)

    def reconcile(self, reservation: Mapping[str, Any], recovery_evidence: Mapping[str, Any]) -> dict[str, Any]:
        aid = reservation["account_id"]
        rid = reservation["reservation_id"]

        def _change(cur: dict[str, Any], db: sqlite3.Connection) -> tuple[dict[str, Any], dict[str, Any]]:
            account = cur["repair_budget_accounts"][aid]
            row = copy.deepcopy(account["reservations"][rid])
            if row["status"] == "settled":
                return {}, row
            never_started = row["status"] == "reserved" and recovery_evidence.get("confirmed_not_started") is True
            usage = {} if never_started else dict(row["upper_bound"])
            row.update(
                status="settled",
                measured_usage=usage,
                evidence_ref=recovery_evidence,
                usage_uncertain=not never_started,
            )
            delta: dict[str, Any] = {"revision": account["revision"] + 1, "reservations": {rid: row}}
            if usage:
                delta["consumed_delta"] = usage
            return {"repair_budget_deltas": {aid: delta}}, row

        return self.write(
            f"budget-reconcile:{rid}",
            "budget.reconcile",
            {"reservation_id": rid, "recovery_evidence": dict(recovery_evidence)},
            _change,
        )

    def remaining(self, *, state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        aid, policy_digest, policy = self._budget_policy()
        replay_reserved = policy.get("final_replay_native_steps_reserved", 0)
        snap = self.snapshot() if state is None else state
        account = snap.get("repair_budget_accounts", {}).get(aid)
        stops = snap.get("repair_controller_stops", {})
        if account is None:
            limits = policy["limits"]
            mode = policy.get("mode", "bounded")
            carry = policy.get("initial_consumed", {})
            consumed = {k: carry.get(k, 0) for k in limits}
            outstanding = {k: 0 for k in limits}
            rev = 0
            started_unix_s = None
            elapsed = 0.0
            usage_breached = False
            finite_breached = False
            initialized = False
        else:
            require(account["policy_digest"] == policy_digest, "binding_mismatch", "Frozen budget account changed")
            limits = account["limits"]
            mode = account.get("mode", "bounded")
            consumed = account["consumed"]
            outstanding = {
                meter: sum(
                    r["upper_bound"].get(meter, 0)
                    for r in account["reservations"].values()
                    if r["status"] in ("reserved", "started")
                )
                for meter in limits
            }
            rev = int(account["revision"])
            started_unix_s = account["started_unix_s"]
            elapsed = max(0.0, time.time() - started_unix_s)
            usage_breached = bool(account.get("usage_bound_breached", False))
            finite_breached = _account_finite_usage_bound_breached(account)
            initialized = True

        rem = {
            k: None if v is None else max(0.0, v - consumed.get(k, 0) - outstanding.get(k, 0))
            for k, v in limits.items()
        }
        non_replay = {
            k: None
            if v is None
            else max(0.0, v - consumed.get(k, 0) - outstanding.get(k, 0) - (replay_reserved if k == "native_steps" else 0))
            for k, v in limits.items()
        }
        elapsed_limit = limits.get("max_elapsed_s")
        exceeded = _exceeded_meters(limits, consumed, elapsed, elapsed_limit)
        depleted = _depleted_meters(limits, rem)
        result = {
            "account_id": aid,
            "mode": mode,
            "policy_digest": policy_digest,
            "initialized": initialized,
            "revision": rev,
            "limits": copy.deepcopy(limits),
            "consumed": copy.deepcopy(consumed),
            "reserved": copy.deepcopy(outstanding),
            "remaining_non_replay": non_replay,
            "remaining": rem,
            "started_unix_s": started_unix_s,
            "elapsed_s": float(elapsed),
            "elapsed_limit_s": elapsed_limit,
            "usage_bound_breached": usage_breached,
            "finite_usage_bound_breached": finite_breached,
            "stopped": aid in stops,
            "exceeded_meters": exceeded,
            "depleted_meters": depleted,
        }
        result["exhausted"] = budget_control_exhausted(result)
        return result

    def can_start_batch(
        self,
        *,
        native_verifications: int = 0,
        native_steps: int = 0,
        candidate_steps: int = 0,
        estimated_elapsed_s: float = 0.0,
        upper_bound: Mapping[str, Any] | None = None,
        purpose: str = "search",
    ) -> BudgetCheckResult:
        snap = self.remaining()
        limits = snap["limits"]
        requested: dict[str, Any] = {}
        if upper_bound is not None:
            for k, v in upper_bound.items():
                requested[k] = v
        for k, v in (
            ("native_verifications", native_verifications),
            ("native_steps", native_steps),
            ("candidate_steps", candidate_steps),
        ):
            if v > 0:
                requested[k] = requested.get(k, 0) + v

        blocking: list[str] = []
        reason: str | None = None
        if snap["stopped"]:
            reason = "controller_stopped"
            blocking.append("controller_stop")
        if (snap["mode"] != "meter_only" and snap["usage_bound_breached"]) or snap["finite_usage_bound_breached"]:
            reason = reason or "usage_bound_breached"
            blocking.append("usage_bound_breached")
        elapsed_limit = snap["elapsed_limit_s"]
        elapsed_s = snap["elapsed_s"]
        elapsed_remaining = None if elapsed_limit is None else max(0.0, float(elapsed_limit) - float(elapsed_s))
        if elapsed_limit is not None and (
            elapsed_s >= elapsed_limit or (estimated_elapsed_s > 0 and elapsed_s + estimated_elapsed_s > elapsed_limit)
        ):
            reason = reason or "max_elapsed_s"
            blocking.append("max_elapsed_s")
        for meter, limit in limits.items():
            if limit is None or meter == "max_elapsed_s":
                continue
            if snap["consumed"].get(meter, 0) > limit:
                reason = reason or "meter_limit"
                blocking.append(meter)
                continue
            req = requested.get(meter, 0)
            if req > 0:
                avail = (
                    snap["remaining_non_replay"][meter]
                    if (meter == "native_steps" and purpose != "replay")
                    else snap["remaining"][meter]
                )
                if avail is not None and req > avail:
                    reason = reason or "meter_limit"
                    blocking.append(meter)
        blocking = list(dict.fromkeys(blocking))
        return BudgetCheckResult(
            allowed=len(blocking) == 0,
            reason=reason,
            blocking_meters=blocking,
            requested=requested,
            limits=snap["limits"],
            consumed=snap["consumed"],
            reserved=snap["reserved"],
            remaining=snap["remaining"],
            remaining_non_replay=snap["remaining_non_replay"],
            elapsed_s=elapsed_s,
            elapsed_limit_s=elapsed_limit,
            elapsed_remaining_s=elapsed_remaining,
            stopped=snap["stopped"],
            mode=snap["mode"],
            account_id=snap["account_id"],
            revision=snap["revision"],
            initialized=snap["initialized"],
        )

    def balance_view(self) -> BudgetBalanceView:
        return BudgetBalanceView(self.remaining, self.can_start_batch)

    def request_stop(self, operation_id: str) -> dict[str, Any]:
        aid, _, _ = self._budget_policy()
        self.budget_account()

        def _signal(cur: dict[str, Any], db: sqlite3.Connection) -> tuple[dict[str, Any], dict[str, Any]]:
            old = cur.get("repair_controller_stops", {}).get(aid)
            if old:
                return {}, old
            marker = {"account_id": aid, "operation_id": operation_id, "reason": "budget_limit"}
            return {"repair_controller_stops": {aid: marker}}, marker

        self.write(f"controller-stop:{aid}:{operation_id}", "controller.stop", {"account_id": aid, "operation_id": operation_id}, _signal)
        return self.stop_status()

    def stop_status(self) -> dict[str, Any]:
        aid, _, _ = self._budget_policy()
        state = self.snapshot()
        require(aid in state.get("repair_controller_stops", {}), "resolve_needed", "No controller budget stop was requested")
        return {
            "schema": "trajectory.controller_stop.v1",
            "status": "safe_boundary_saved",
            "reason": "budget_limit",
            "account_id": aid,
            "jobs": {},
        }


__all__ = [
    "BudgetBalanceView",
    "BudgetCheckResult",
    "Ledger",
    "LedgerStore",
    "budget_control_exhausted",
    "compact_budget_line",
    "publish_artifact",
    "publish_immutable",
    "read_strict_json",
    "utc_now",
]
