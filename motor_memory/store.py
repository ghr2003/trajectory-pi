"""Three-zone physical storage isolation and immutable source_video_family_id anti-leakage store."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Mapping, Sequence

from .capture import UNKNOWN
from .eligibility import (
    POOL_DIAGNOSTIC,
    POOL_NEGATIVE,
    POOL_POSITIVE,
    POOL_QUARANTINE,
    EligibilityDecision,
    SelfVerificationForbiddenError,
    assert_independent_reviewer,
    evaluate_eligibility,
)

_UNKNOWN_FAMILY_TOKENS = frozenset({'', 'unknown', 'none', 'null', 'missing', 'na', 'n/a'})
_DERIVATION_SUFFIX_RE = re.compile(
    r'(?:(?:::|#).+$|(?:__|_|-)(?:reenc(?:oded)?|transcod(?:ed|e)|crop(?:ped)?|trim(?:med)?|clip|subclip|mirror(?:ed)?|flip(?:ped)?|fps\d+|res\d+|crf\d+|h26[45]|v\d+|derived|aug(?:mented)?).*)$',
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _atomic_write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def canonicalize_family_id(
    raw_family_id: str | None,
    *,
    origin_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Resolve immutable root ``source_video_family_id`` across re-encodes, crops, and derived variants."""
    meta = origin_metadata if isinstance(origin_metadata, Mapping) else {}
    for k in ('root_family_id', 'immutable_family_id', 'parent_family_id', 'derived_from_family_id', 'derived_from'):
        val = str(meta.get(k) or '').strip()
        if val and val.lower() not in _UNKNOWN_FAMILY_TOKENS:
            return canonicalize_family_id(val, origin_metadata=None)

    raw = str(raw_family_id or '').strip()
    if raw.lower() in _UNKNOWN_FAMILY_TOKENS:
        return UNKNOWN
    # Strip structural derivation tags (::crop, #v2, _reencoded, _h264, _fps30, etc.) iteratively
    cur = raw
    for _ in range(4):
        nxt = _DERIVATION_SUFFIX_RE.sub('', cur).strip(' _-:#')
        if not nxt or nxt == cur:
            break
        cur = nxt
    return cur if cur.lower() not in _UNKNOWN_FAMILY_TOKENS else UNKNOWN


def extract_family_lineage(
    raw_family_id: str | None,
    *,
    origin_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build immutable family identity + lineage tokens for anti-leakage pre-filtering."""
    meta = origin_metadata if isinstance(origin_metadata, Mapping) else {}
    root_id = canonicalize_family_id(raw_family_id, origin_metadata=meta)
    aliases: set[str] = set()
    for candidate in (
        raw_family_id,
        root_id,
        meta.get('root_family_id'),
        meta.get('parent_family_id'),
        meta.get('derived_from_family_id'),
        meta.get('derived_from'),
        meta.get('source_video_family_id'),
    ):
        s = str(candidate or '').strip()
        if s and s.lower() not in _UNKNOWN_FAMILY_TOKENS:
            aliases.add(s)
            canon = canonicalize_family_id(s)
            if canon != UNKNOWN:
                aliases.add(canon)
    for item in (meta.get('lineage_family_ids') or ()):
        s = str(item or '').strip()
        if s and s.lower() not in _UNKNOWN_FAMILY_TOKENS:
            aliases.add(s)
            canon = canonicalize_family_id(s)
            if canon != UNKNOWN:
                aliases.add(canon)

    video_sha = str(meta.get('raw_video_sha256') or meta.get('source_video_sha256') or '').strip()
    return {
        'root_family_id': root_id,
        'raw_family_id': str(raw_family_id or UNKNOWN).strip() or UNKNOWN,
        'lineage_ids': sorted(aliases),
        'raw_video_sha256': video_sha if video_sha else UNKNOWN,
    }


def is_same_video_family(
    record_family: Mapping[str, Any] | str | None,
    query_family: Mapping[str, Any] | str | None,
) -> bool:
    """Return True if two records belong to the same immutable video family or share lineage/hash."""
    if isinstance(record_family, Mapping):
        rec_lin = record_family
    else:
        rec_lin = extract_family_lineage(str(record_family) if record_family is not None else None)

    if isinstance(query_family, Mapping):
        q_lin = query_family
    else:
        q_lin = extract_family_lineage(str(query_family) if query_family is not None else None)

    rec_root = str(rec_lin.get('root_family_id') or UNKNOWN)
    q_root = str(q_lin.get('root_family_id') or UNKNOWN)
    if rec_root == UNKNOWN or q_root == UNKNOWN:
        return True  # Fail closed: unknown source cannot pass cross-video filter!
    if rec_root == q_root:
        return True

    rec_aliases = set(str(x) for x in (rec_lin.get('lineage_ids') or ()) if x != UNKNOWN)
    q_aliases = set(str(x) for x in (q_lin.get('lineage_ids') or ()) if x != UNKNOWN)
    if rec_aliases & q_aliases:
        return True

    rec_sha = str(rec_lin.get('raw_video_sha256') or UNKNOWN)
    q_sha = str(q_lin.get('raw_video_sha256') or UNKNOWN)
    if rec_sha != UNKNOWN and q_sha != UNKNOWN and rec_sha == q_sha:
        return True
    return False


class MotorMemoryStore:
    """Physically isolated 3-zone storage: ``episodic_memory/``, ``quarantine/``, ``snapshots/<id>/``."""

    def __init__(
        self,
        *,
        storage_root: str | Path,
        run_root: str | Path | None = None,
        run_id: str = 'default_run',
    ) -> None:
        self.storage_root = Path(storage_root).resolve()
        self.motor_root = self.storage_root / 'motor_memory'
        self.quarantine_dir = self.motor_root / 'quarantine'
        self.snapshots_dir = self.motor_root / 'snapshots'
        self.run_root = Path(run_root).resolve() if run_root is not None else (self.storage_root / 'runs' / str(run_id))
        self.episodic_dir = self.run_root / 'repair' / 'episodic_memory'
        self.run_id = str(run_id)
        self._lock = threading.Lock()

    def ensure_layout(self) -> None:
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.episodic_dir.mkdir(parents=True, exist_ok=True)

    def _enrich_bundle_family(
        self,
        bundle: Mapping[str, Any],
        *,
        origin_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        b = copy.deepcopy(dict(bundle))
        raw_fam = str(b.get('source_video_family_id') or UNKNOWN)
        lineage = extract_family_lineage(raw_fam, origin_metadata=origin_metadata)
        b['source_video_family_id'] = lineage['root_family_id']
        b['family_lineage'] = lineage
        return b, lineage

    def store_episodic(
        self,
        bundle: Mapping[str, Any],
        *,
        run_id: str | None = None,
        origin_metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Persist short-term same-run episodic experience under ``<run_root>/repair/episodic_memory/``."""
        eff_run = str(run_id or self.run_id)
        b, _ = self._enrich_bundle_family(bundle, origin_metadata=origin_metadata)
        b['zone'] = 'episodic_memory'
        b['run_id'] = eff_run
        b['stored_at_utc'] = _utc_now()
        bid = str(b.get('bundle_id') or 'mb_episodic')
        out_path = self.episodic_dir / f'{bid}.json'
        with self._lock:
            self.episodic_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(out_path, b)
        return out_path

    def ingest_bundle(
        self,
        bundle: Mapping[str, Any],
        *,
        eligibility: EligibilityDecision | None = None,
        origin_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ingest a MicroBundle into ``quarantine/`` (or stage verified decision for snapshot publish)."""
        b, lineage = self._enrich_bundle_family(bundle, origin_metadata=origin_metadata)
        root_fam = lineage['root_family_id']

        if eligibility is None:
            outcome = b.get('outcome') if isinstance(b.get('outcome'), Mapping) else {}
            eligibility = evaluate_eligibility(
                physics_status=str(outcome.get('physics_status') or UNKNOWN),
                demo_fidelity_status='pending',
                physics_window_s=b.get('window_s'),
                demo_window_s=None,
                source_video_family_id=root_fam,
            )

        # Missing/unknown source ALWAYS forces quarantine regardless of prior decision
        if root_fam == UNKNOWN:
            eligibility = EligibilityDecision(
                pool=POOL_QUARANTINE,
                physics_status=eligibility.physics_status,
                demo_fidelity_status=eligibility.demo_fidelity_status,
                verified_time_range=None,
                reviewer_identity=eligibility.reviewer_identity,
                evidence_refs=eligibility.evidence_refs,
                controls_allowed=False,
                reason='missing_or_unknown_source_video_family_id',
            )

        # Enforce control lock on non-positive or unverified bundles
        val_pay = b.setdefault('value_payload', {})
        if isinstance(val_pay, dict) and (eligibility.pool != POOL_POSITIVE or not eligibility.controls_allowed):
            val_pay['controls_locked'] = True
            val_pay['control_responses'] = None

        record = {
            'bundle': b,
            'eligibility': eligibility.to_dict(),
            'pool': eligibility.pool,
            'source_video_family_id': root_fam,
            'family_lineage': lineage,
            'ingested_at_utc': _utc_now(),
        }

        bid = str(b.get('bundle_id') or 'mb_item')
        if eligibility.pool == POOL_QUARANTINE:
            out_path = self.quarantine_dir / f'{bid}.json'
            with self._lock:
                self.quarantine_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write_json(out_path, record)
            return {'zone': 'quarantine', 'pool': POOL_QUARANTINE, 'path': str(out_path), 'record': record}

        # Verified positive/diagnostic/negative records stage in quarantine/staged_verified until snapshot publish
        staged_path = self.quarantine_dir / 'staged_verified' / f'{bid}.json'
        with self._lock:
            staged_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(staged_path, record)
        return {'zone': 'staged_verified', 'pool': eligibility.pool, 'path': str(staged_path), 'record': record}

    def publish_snapshot(
        self,
        snapshot_id: str,
        records: Sequence[Mapping[str, Any]] | None = None,
        *,
        encoder_version: str = 'dinov2_vits14_cpu_motion_v1',
        normalization_stats: Mapping[str, Any] | None = None,
    ) -> Path:
        """Publish an immutable, read-only snapshot under ``snapshots/<snapshot_id>/``."""
        sid = str(snapshot_id or '').strip()
        if not sid:
            raise ValueError('snapshot_id must be non-empty')
        snap_dir = self.snapshots_dir / sid
        if (snap_dir / 'SNAPSHOT_MANIFEST.json').is_file():
            raise FileExistsError(f'Snapshot {sid!r} already exists and is immutable')

        with self._lock:
            staged_items: list[dict[str, Any]] = []
            if records is not None:
                staged_items = [copy.deepcopy(dict(r)) for r in records]
            else:
                staged_dir = self.quarantine_dir / 'staged_verified'
                if staged_dir.is_dir():
                    for p in sorted(staged_dir.glob('*.json')):
                        staged_items.append(json.loads(p.read_text(encoding='utf-8')))

            for sub in (POOL_POSITIVE, POOL_DIAGNOSTIC, POOL_NEGATIVE):
                (snap_dir / sub).mkdir(parents=True, exist_ok=True)

            counts = {POOL_POSITIVE: 0, POOL_DIAGNOSTIC: 0, POOL_NEGATIVE: 0}
            skipped_quarantine = 0
            families_present: set[str] = set()

            for item in staged_items:
                rec = dict(item)
                b = rec.get('bundle') if isinstance(rec.get('bundle'), Mapping) else rec
                elig = rec.get('eligibility') if isinstance(rec.get('eligibility'), Mapping) else {}
                pool = str(rec.get('pool') or elig.get('pool') or POOL_QUARANTINE)
                lineage = rec.get('family_lineage') or extract_family_lineage(b.get('source_video_family_id'))
                root_fam = str(lineage.get('root_family_id') or UNKNOWN)

                # Hard anti-leakage gate at snapshot publication: quarantine & unknown sources NEVER enter snapshot!
                if pool not in (POOL_POSITIVE, POOL_DIAGNOSTIC, POOL_NEGATIVE) or root_fam == UNKNOWN:
                    skipped_quarantine += 1
                    continue

                # Deep M10-A re-verification on explicit records (never allow unverified/self-verified positive admission)
                if pool == POOL_POSITIVE:
                    if str(elig.get('physics_status') or '') != 'passed' or str(elig.get('demo_fidelity_status') or '') != 'verified':
                        skipped_quarantine += 1
                        continue
                    if not elig.get('verified_time_range') or not elig.get('evidence_refs'):
                        skipped_quarantine += 1
                        continue
                    try:
                        assert_independent_reviewer(elig.get('reviewer_identity'))
                    except SelfVerificationForbiddenError:
                        skipped_quarantine += 1
                        continue
                elif pool == POOL_DIAGNOSTIC:
                    if str(elig.get('demo_fidelity_status') or '') != 'verified' or not elig.get('verified_time_range') or not elig.get('evidence_refs'):
                        skipped_quarantine += 1
                        continue
                    try:
                        assert_independent_reviewer(elig.get('reviewer_identity'))
                    except SelfVerificationForbiddenError:
                        skipped_quarantine += 1
                        continue

                b_copy = copy.deepcopy(dict(b))
                b_copy['source_video_family_id'] = root_fam
                b_copy['family_lineage'] = lineage
                if pool != POOL_POSITIVE:
                    vp = b_copy.setdefault('value_payload', {})
                    if isinstance(vp, dict):
                        vp['controls_locked'] = True
                        vp['control_responses'] = None

                out_rec = {
                    'bundle': b_copy,
                    'eligibility': dict(elig),
                    'pool': pool,
                    'source_video_family_id': root_fam,
                    'family_lineage': lineage,
                    'snapshot_id': sid,
                }
                bid = str(b_copy.get('bundle_id') or hashlib.sha256(json.dumps(b_copy, sort_keys=True).encode()).hexdigest()[:16])
                _atomic_write_json(snap_dir / pool / f'{bid}.json', out_rec)
                counts[pool] += 1
                families_present.add(root_fam)

            manifest = {
                'schema': 'motor_memory.snapshot_manifest.v1',
                'snapshot_id': sid,
                'published': True,
                'readonly': True,
                'published_at_utc': _utc_now(),
                'encoder_version': str(encoder_version),
                'normalization_stats': copy.deepcopy(dict(normalization_stats or {})),
                'counts': counts,
                'skipped_quarantine_or_unknown': skipped_quarantine,
                'source_video_families': sorted(families_present),
            }
            _atomic_write_json(snap_dir / 'SNAPSHOT_MANIFEST.json', manifest)
        return snap_dir

    def load_episodic_records(self, *, run_id: str | None = None) -> list[dict[str, Any]]:
        """Read-only load of short-term episodic records strictly for the same ``run_id``."""
        eff_run = str(run_id or self.run_id)
        if not self.episodic_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for p in sorted(self.episodic_dir.glob('*.json')):
            doc = json.loads(p.read_text(encoding='utf-8'))
            if str(doc.get('run_id') or '') == eff_run:
                out.append(doc)
        return out

    def load_quarantine_records(self) -> list[dict[str, Any]]:
        if not self.quarantine_dir.is_dir():
            return []
        return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(self.quarantine_dir.glob('*.json'))]

    def query_snapshot_candidates(
        self,
        snapshot_id: str,
        *,
        query_source_video_family_id: str | None,
        query_origin_metadata: Mapping[str, Any] | None = None,
        pools: Sequence[str] = (POOL_POSITIVE, POOL_DIAGNOSTIC, POOL_NEGATIVE),
        allow_same_family: bool = False,
    ) -> dict[str, Any]:
        """Hard pre-filter snapshot records BEFORE nearest-neighbor indexing.

        Blocks:
        - Missing / `'unknown'` source records (fail-closed)
        - Same ``source_video_family_id`` and all re-encoded/cropped/derived lineage variants
          when ``allow_same_family=False`` (cross-video evaluation default)
        - Quarantine items (physically outside ``snapshots/``)
        """
        snap_dir = self.snapshots_dir / str(snapshot_id)
        manifest_p = snap_dir / 'SNAPSHOT_MANIFEST.json'
        if not manifest_p.is_file():
            return {'records': [], 'filtered_out': [], 'manifest': None}
        manifest = json.loads(manifest_p.read_text(encoding='utf-8'))

        q_lineage = extract_family_lineage(query_source_video_family_id, origin_metadata=query_origin_metadata)
        eligible: list[dict[str, Any]] = []
        filtered_out: list[dict[str, str]] = []

        for pool in pools:
            if pool not in (POOL_POSITIVE, POOL_DIAGNOSTIC, POOL_NEGATIVE):
                continue
            pdir = snap_dir / pool
            if not pdir.is_dir():
                continue
            for fp in sorted(pdir.glob('*.json')):
                rec = json.loads(fp.read_text(encoding='utf-8'))
                b = rec.get('bundle') if isinstance(rec.get('bundle'), Mapping) else {}
                bid = str(b.get('bundle_id') or fp.stem)
                r_lin = rec.get('family_lineage') or extract_family_lineage(rec.get('source_video_family_id') or b.get('source_video_family_id'))
                r_root = str(r_lin.get('root_family_id') or UNKNOWN)
                if r_root == UNKNOWN:
                    filtered_out.append({'bundle_id': bid, 'reason': 'unknown_source_video_family_id'})
                    continue
                if not allow_same_family and is_same_video_family(r_lin, q_lineage):
                    filtered_out.append({'bundle_id': bid, 'reason': 'same_source_video_family_blocked'})
                    continue
                eligible.append(rec)

        return {
            'records': eligible,
            'filtered_out': filtered_out,
            'manifest': manifest,
            'query_family_lineage': q_lineage,
        }


__all__ = [
    'MotorMemoryStore',
    'canonicalize_family_id',
    'extract_family_lineage',
    'is_same_video_family',
]
