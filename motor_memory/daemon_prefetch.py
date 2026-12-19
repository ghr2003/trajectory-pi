"""Decoupled asynchronous background prefetch worker for DomainDaemon."""
from __future__ import annotations

import copy
import queue
import threading
import time
from typing import Any, Mapping

from .advisor import AdvisoryDecision, MemoryAdvisor


class MotorMemoryPrefetchWorker:
    """Bounded-queue background worker registered on ``DomainDaemon.register_background_worker``.

    Completely decoupled from Native worker pools and GPU 0 locks; never blocks RPC calls.
    """

    def __init__(
        self,
        *,
        advisor: MemoryAdvisor,
        mode: str = 'shadow',
        max_queue_size: int = 32,
        repeat_instability_threshold: int = 2,
    ) -> None:
        self._advisor = advisor
        self._mode = str(mode)
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max(2, int(max_queue_size)))
        self._repeat_threshold = max(2, int(repeat_instability_threshold))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._origin_failures: dict[tuple[int, str, str], int] = {}
        self._active_head_rev: int = 0
        self._active_plan_digest: str = ''
        self._paused: bool = False
        self._finished: bool = False
        self._decisions: list[dict[str, Any]] = []
        self._local_prefetched: list[dict[str, Any]] = []
        self._shadow_metrics: dict[str, int] = {
            'processed': 0,
            'local_prefetches': 0,
            'offers': 0,
            'abstains': 0,
            'stale_dropped': 0,
            'shadow_suppressed': 0,
        }

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name='motor-memory-prefetch',
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)

    close = stop
    shutdown = stop

    def update_session_state(
        self,
        *,
        head_revision: int | None = None,
        contact_plan_digest: str | None = None,
        paused: bool | None = None,
        finished: bool | None = None,
    ) -> None:
        with self._state_lock:
            changed = False
            if head_revision is not None and int(head_revision) != self._active_head_rev:
                self._active_head_rev = int(head_revision)
                changed = True
            if contact_plan_digest is not None and str(contact_plan_digest) != self._active_plan_digest:
                self._active_plan_digest = str(contact_plan_digest)
                changed = True
            if paused is not None:
                self._paused = bool(paused)
            if finished is not None:
                self._finished = bool(finished)
            if changed:
                self._advisor.revoke_stale_offers()

    def submit_origin_event(
        self,
        *,
        event_kind: str,
        origin_key: str,
        query_bundle: Mapping[str, Any],
        head_revision: int = 0,
        contact_plan_digest: str = '',
        snapshot_id: str | None = None,
    ) -> bool:
        """Enqueue an ``_origin_ledger`` trigger without blocking the caller."""
        with self._state_lock:
            if self._paused or self._finished or self._stop_event.is_set():
                return False
            self._active_head_rev = int(head_revision)
            self._active_plan_digest = str(contact_plan_digest)
            kind = str(event_kind or '').strip().lower()
            if kind == 'smooth_progress':
                self._advisor.revoke_stale_offers()
                return False
            key = (int(head_revision), str(contact_plan_digest), str(origin_key))
            if kind == 'instability':
                cnt = self._origin_failures.get(key, 0) + 1
                self._origin_failures[key] = cnt
                trigger_system2 = cnt >= self._repeat_threshold
            elif kind in ('phase_entry', 'explicit_consult'):
                trigger_system2 = kind == 'explicit_consult'
            else:
                trigger_system2 = False

        item = {
            'event_kind': kind,
            'origin_key': str(origin_key),
            'query_bundle': copy.deepcopy(dict(query_bundle)),
            'head_revision': int(head_revision),
            'contact_plan_digest': str(contact_plan_digest),
            'snapshot_id': snapshot_id,
            'trigger_system2': trigger_system2,
            'enqueued_at': time.monotonic(),
        }
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            return False

    def _is_stale_or_inactive(self, item: Mapping[str, Any]) -> bool:
        with self._state_lock:
            if self._paused or self._finished or self._stop_event.is_set():
                return True
            if int(item.get('head_revision', 0)) != self._active_head_rev:
                return True
            if str(item.get('contact_plan_digest', '')) != self._active_plan_digest:
                return True
            return False

    def _process_item(self, item: Mapping[str, Any]) -> None:
        if self._is_stale_or_inactive(item):
            with self._state_lock:
                self._shadow_metrics['stale_dropped'] += 1
            return

        if not bool(item.get('trigger_system2', False)):
            # Local pre-retrieval warmup only (zero System 2 LLM budget spent)
            sid = item.get('snapshot_id') or self._advisor._snapshot_id
            if sid:
                q_bundle = item['query_bundle']
                q_fam = str(q_bundle.get('source_video_family_id') or self._advisor._source_video_family_id)
                q_origin_meta = q_bundle.get('family_lineage') or q_bundle.get('origin_metadata')
                pre = self._advisor._store.query_snapshot_candidates(
                    sid,
                    query_source_video_family_id=q_fam,
                    query_origin_metadata=q_origin_meta if isinstance(q_origin_meta, Mapping) else None,
                )
                if pre['records']:
                    res = self._advisor._index.search(q_bundle, pre['records'])
                    with self._state_lock:
                        self._local_prefetched = list(res['hits'])
                        self._shadow_metrics['local_prefetches'] += 1
                        self._shadow_metrics['processed'] += 1
                    return
            with self._state_lock:
                self._shadow_metrics['processed'] += 1
            return

        dec: AdvisoryDecision = self._advisor.review_and_compose(
            item['query_bundle'],
            snapshot_id=item.get('snapshot_id'),
        )
        # Re-verify freshness after async review completes before surfacing
        if self._is_stale_or_inactive(item):
            self._advisor.revoke_stale_offers()
            with self._state_lock:
                self._shadow_metrics['stale_dropped'] += 1
            return

        with self._state_lock:
            self._shadow_metrics['processed'] += 1
            if dec.status == 'OFFER':
                self._shadow_metrics['offers'] += 1
                if self._mode == 'shadow':
                    self._shadow_metrics['shadow_suppressed'] += 1
                    self._advisor.revoke_stale_offers()
            else:
                self._shadow_metrics['abstains'] += 1
            self._decisions.append({
                'event_kind': item['event_kind'],
                'origin_key': item['origin_key'],
                'status': dec.status,
                'offer_id': dec.offer_id if self._mode == 'assist' else None,
                'chat_hint': dec.chat_hint if self._mode == 'assist' else '',
                'reason': dec.reason,
                'mode': self._mode,
            })
            if len(self._decisions) > 64:
                self._decisions = self._decisions[-64:]

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self._queue.task_done()
                break
            try:
                self._process_item(item)
            finally:
                self._queue.task_done()

    def flush(self, timeout_s: float = 5.0) -> None:
        """Wait for queued prefetch tasks to drain (useful in deterministic tests)."""
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.01)

    def metrics(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                'mode': self._mode,
                **self._shadow_metrics,
                'local_prefetch_count': len(self._local_prefetched),
                'recent_decisions': list(self._decisions[-16:]),
            }

    def local_prefetched_hits(self) -> list[dict[str, Any]]:
        with self._state_lock:
            return copy.deepcopy(self._local_prefetched)


def make_daemon_prefetch_factory(
    *,
    advisor: MemoryAdvisor,
    mode: str = 'shadow',
    max_queue_size: int = 32,
):
    """Build factory compatible with ``DomainDaemon.register_background_worker``."""

    def _factory(_daemon_or_tools: Any) -> MotorMemoryPrefetchWorker:
        return MotorMemoryPrefetchWorker(
            advisor=advisor,
            mode=mode,
            max_queue_size=max_queue_size,
        )

    return _factory


__all__ = [
    'MotorMemoryPrefetchWorker',
    'make_daemon_prefetch_factory',
]
