"""Five-modality continuous index, CPU-only M_video encoder, and zero-text retrieval."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .capture import UNKNOWN
from .transforms import mirror_geometry, reindex_hands

HAS_TORCH: bool = importlib.util.find_spec('torch') is not None


class OptionalTorchUnavailableError(ImportError):
    """Raised when torch-only DINOv2 encoder is requested without torch installed."""


def _is_missing(val: Any) -> bool:
    return val is None or val == UNKNOWN or val == 'unmeasured'


def _as_finite_float(val: Any) -> float | None:
    if _is_missing(val) or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _summary_stats_1d(vals: Any) -> list[float] | None:
    """Convert variable-length numeric sequence into fixed 4D `[mean, std, first, last]` descriptor."""
    if _is_missing(vals):
        return None
    arr_list: list[float] = []
    if isinstance(vals, (list, tuple, np.ndarray)):
        for item in vals:
            f = _as_finite_float(item)
            if f is not None:
                arr_list.append(f)
    else:
        f = _as_finite_float(vals)
        if f is not None:
            arr_list.append(f)
    if not arr_list:
        return None
    a = np.asarray(arr_list, dtype=np.float64)
    return [float(np.mean(a)), float(np.std(a)), float(a[0]), float(a[-1])]


def _vec_list_stats(vals: Any, dim: int = 3) -> list[float] | None:
    if _is_missing(vals):
        return None
    if isinstance(vals, (list, tuple, np.ndarray)):
        arr = np.asarray(vals, dtype=np.float64)
        if arr.ndim == 1 and arr.shape[0] == dim and np.all(np.isfinite(arr)):
            return arr.tolist()
        if arr.ndim == 2 and arr.shape[1] == dim and arr.shape[0] > 0:
            fin = arr[np.all(np.isfinite(arr), axis=-1)]
            if fin.shape[0] > 0:
                return np.concatenate([np.mean(fin, axis=0), fin[-1]]).tolist()
    return None


class VideoStreamEncoder:
    """CPU-only, thread-limited spatiotemporal ``M_video`` encoder (never allocates GPU 0 VRAM).

    Combines spatial patch projection / optional frozen ViT-S/14 weights with explicit temporal
    binning and frame-difference motion fields so video semantics are never static single-frame.
    """

    def __init__(
        self,
        *,
        device: str = 'cpu',
        max_threads: int = 2,
        n_temporal_bins: int = 4,
        patch_grid: int = 4,
        prefer_torch: bool = True,
        weights_path: str | None = None,
    ) -> None:
        dev = str(device or 'cpu').strip().lower()
        if dev != 'cpu':
            raise ValueError(
                f'VideoStreamEncoder forbids non-CPU device {device!r} to prevent GPU 0 VRAM contention'
            )
        self.device = 'cpu'
        self.max_threads = max(1, int(max_threads))
        self.n_temporal_bins = max(1, int(n_temporal_bins))
        self.patch_grid = max(2, int(patch_grid))
        self.use_torch = bool(prefer_torch and HAS_TORCH)
        self._weights_path = weights_path
        self._has_pretrained_weights = False
        self._torch_proj: Any = None
        if self.use_torch:
            self._init_torch_cpu_vit_patch_encoder()

    def _init_torch_cpu_vit_patch_encoder(self) -> None:
        if not HAS_TORCH:
            raise OptionalTorchUnavailableError('torch is required for CPU patch projection / ViT encoder')
        import torch

        torch.set_num_threads(self.max_threads)
        patch_dim = 3 * 14 * 14
        embed_dim = 384
        if self._weights_path:
            loaded = torch.load(self._weights_path, map_location='cpu', weights_only=True)
            if isinstance(loaded, torch.Tensor) and loaded.shape == (patch_dim, embed_dim):
                self._torch_proj = loaded.to(dtype=torch.float32)
                self._has_pretrained_weights = True
                return
        # Offline lightweight fixed patch projection (strictly CPU, zero network weight download)
        gen = torch.Generator(device='cpu')
        gen.manual_seed(20261215)
        w = torch.randn((patch_dim, embed_dim), generator=gen, dtype=torch.float32) / math.sqrt(float(patch_dim))
        self._torch_proj = w

    def encode_frames(self, frames: Any) -> dict[str, Any]:
        """Encode ``(T, H, W, 3)`` uint8/float RGB frames into temporal + motion-field embedding."""
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] == 0:
            raise ValueError(f'Expected RGB frames (T, H, W, 3), got {arr.shape}')
        if float(np.max(arr)) > 1.5:
            arr = arr / 255.0

        T, H, W, _ = arr.shape
        # Explicit temporal binning into n_temporal_bins
        bin_edges = np.linspace(0, T, self.n_temporal_bins + 1, dtype=int)
        temporal_spatial_feats: list[np.ndarray] = []
        motion_feats: list[np.ndarray] = []

        if self.use_torch:
            import torch

            torch.set_num_threads(self.max_threads)
            with torch.no_grad():
                t_arr = torch.from_numpy(arr).to(device='cpu', dtype=torch.float32)
                # Resize / pool to 14x14 patches for ViT-S/14-aligned spatial tokens
                nchw = t_arr.permute(0, 3, 1, 2)
                pooled = torch.nn.functional.adaptive_avg_pool2d(nchw, (14 * 2, 14 * 2))
                patches = pooled.unfold(2, 14, 14).unfold(3, 14, 14)  # (T, 3, 2, 2, 14, 14)
                tokens = patches.permute(0, 2, 3, 1, 4, 5).reshape(T, 4, 3 * 14 * 14)
                emb_tokens = torch.tanh(tokens @ self._torch_proj).mean(dim=1)  # (T, 384)
                # Reduce 384 -> compact 24-d summary per frame cleanly without extra model weight downloads
                frame_spatial = emb_tokens.view(T, 24, 16).mean(dim=-1).cpu().numpy()
        else:
            # Pure-NumPy spatial grid encoding (works identically without torch on venv312)
            g = self.patch_grid
            hs = np.array_split(np.arange(H), g)
            ws = np.array_split(np.arange(W), g)
            frame_vecs: list[np.ndarray] = []
            for t in range(T):
                cells = []
                for hy in hs:
                    for wx in ws:
                        block = arr[t][np.ix_(hy, wx)]
                        cells.append(np.mean(block, axis=(0, 1)))
                frame_vecs.append(np.concatenate(cells, axis=0))
            frame_spatial = np.stack(frame_vecs, axis=0)

        # Temporal frame-difference motion field features (local grid flow magnitude + signed dx/dy proxy)
        if T >= 2:
            diffs = np.diff(arr, axis=0)  # (T-1, H, W, 3)
            gray_diff = np.mean(diffs, axis=-1)
            gx = np.diff(arr[:-1].mean(axis=-1), axis=2, prepend=arr[:-1, :, :1, :].mean(axis=-1))
            gy = np.diff(arr[:-1].mean(axis=-1), axis=1, prepend=arr[:-1, :1, :, :].mean(axis=-1))
            motion_energy = np.mean(np.abs(gray_diff), axis=(1, 2))
            flow_x_proxy = np.mean(gray_diff * np.sign(gx), axis=(1, 2))
            flow_y_proxy = np.mean(gray_diff * np.sign(gy), axis=(1, 2))
            motion_per_step = np.stack([motion_energy, flow_x_proxy, flow_y_proxy], axis=-1)
        else:
            motion_per_step = np.zeros((1, 3), dtype=np.float32)

        for bi in range(self.n_temporal_bins):
            s0, s1 = int(bin_edges[bi]), max(int(bin_edges[bi]) + 1, int(bin_edges[bi + 1]))
            s1 = min(T, s1)
            temporal_spatial_feats.append(np.mean(frame_spatial[s0:s1], axis=0))
            m0 = min(len(motion_per_step) - 1, s0)
            m1 = max(m0 + 1, min(len(motion_per_step), s1))
            motion_feats.append(np.mean(motion_per_step[m0:m1], axis=0))

        vec = np.concatenate(temporal_spatial_feats + motion_feats, axis=0).astype(np.float64)
        backend_name = (
            'torch_cpu_dinov2_vits14_motion'
            if (self.use_torch and self._has_pretrained_weights)
            else ('torch_cpu_patch_proj_motion' if self.use_torch else 'numpy_cpu_patch_motion')
        )
        return {
            'backend': backend_name,
            'device': 'cpu',
            'max_threads': self.max_threads,
            'n_temporal_bins': self.n_temporal_bins,
            'vector': vec.tolist(),
            'motion_energy_mean': float(np.mean(motion_per_step[:, 0])),
        }


def _slot_put(dst: np.ndarray, offset: int, width: int, vals: Any) -> int:
    """Write ``vals`` into fixed slice ``dst[offset:offset+width]``; missing/non-finite stay ``NaN``."""
    if not _is_missing(vals):
        if isinstance(vals, (list, tuple, np.ndarray)):
            arr = np.asarray(vals, dtype=np.float64).reshape(-1)
            n = min(width, arr.size)
            for i in range(n):
                if math.isfinite(float(arr[i])):
                    dst[offset + i] = float(arr[i])
        else:
            fv = _as_finite_float(vals)
            if fv is not None and width >= 1:
                dst[offset] = fv
    return offset + width


def encode_hand_modality_vectors(hand_mod: Mapping[str, Any]) -> dict[str, np.ndarray | None]:
    """Extract fixed-slot, NaN-masked numeric feature vectors for all 5 single-hand modalities.

    Each physical quantity occupies an immutable fixed slot position so missing (`UNKNOWN`)
    fields never shift subsequent dimensions or cause cross-quantity subtraction.
    """
    out: dict[str, np.ndarray | None] = {
        'M_video': None,
        'M_geo': None,
        'M_body': None,
        'M_dyn': None,
        'M_future': None,
    }

    # 1. M_video
    mv = hand_mod.get('M_video') if isinstance(hand_mod.get('M_video'), Mapping) else {}
    emb = mv.get('embedding')
    if isinstance(emb, Mapping) and not _is_missing(emb.get('vector')):
        v = np.asarray(emb['vector'], dtype=np.float64).reshape(-1)
        if v.size > 0 and np.any(np.isfinite(v)):
            out['M_video'] = v
    elif isinstance(emb, (list, tuple, np.ndarray)):
        v = np.asarray(emb, dtype=np.float64).reshape(-1)
        if v.size > 0 and np.any(np.isfinite(v)):
            out['M_video'] = v

    # 2. M_geo: fixed 21 slots [eig(3), shape_ratios(2), norm_hist(8), ray_hist(6), thickness(1), mass(1)]
    mg = hand_mod.get('M_geo') if isinstance(hand_mod.get('M_geo'), Mapping) else {}
    geo_vec = np.full(21, np.nan, dtype=np.float64)
    off = 0
    off = _slot_put(geo_vec, off, 3, mg.get('eigenvalues_m2'))
    off = _slot_put(geo_vec, off, 2, mg.get('shape_ratios'))
    off = _slot_put(geo_vec, off, 8, mg.get('normal_angle_hist'))
    off = _slot_put(geo_vec, off, 6, mg.get('ray_clearance_hist'))
    off = _slot_put(geo_vec, off, 1, mg.get('opposing_thickness_m'))
    _slot_put(geo_vec, off, 1, mg.get('object_mass_kg'))
    if np.any(np.isfinite(geo_vec)):
        out['M_geo'] = geo_vec

    # 3. M_body: fixed 18 slots (3 * 6 for [mean(3), last(3)] of ecc, approach_dir, ee_normal)
    mb = hand_mod.get('M_body') if isinstance(hand_mod.get('M_body'), Mapping) else {}
    cross = mb.get('cross_morphology') if isinstance(mb.get('cross_morphology'), Mapping) else {}
    body_vec = np.full(18, np.nan, dtype=np.float64)
    off = 0
    for k in ('wrist_eccentricity_m', 'approach_dir_world', 'ee_normal_world'):
        off = _slot_put(body_vec, off, 6, _vec_list_stats(cross.get(k), 3))
    if np.any(np.isfinite(body_vec)):
        out['M_body'] = body_vec

    # 4. M_dyn: fixed 52 slots [4*4 scalar stats, 5*6 vec stats, 6 contact wrench]
    md = hand_mod.get('M_dyn') if isinstance(hand_mod.get('M_dyn'), Mapping) else {}
    dyn_vec = np.full(52, np.nan, dtype=np.float64)
    off = 0
    for sk in ('total_normal_force_n', 'weakest_opposing_load_share', 'weakest_load_share_rate_hz', 'tangential_slip_speed_series_m_s'):
        off = _slot_put(dyn_vec, off, 4, _summary_stats_1d(md.get(sk)))
    for vk in ('tangential_rel_velocity_world_m_s', 'rel_angular_velocity_world_rad_s', 'wrist_cmd_linear_world', 'wrist_cmd_angular_world', 'wrist_torque_world_nm'):
        off = _slot_put(dyn_vec, off, 6, _vec_list_stats(md.get(vk), 3))
    _slot_put(dyn_vec, off, 6, md.get('force_torque_contact'))
    if np.any(np.isfinite(dyn_vec)):
        out['M_dyn'] = dyn_vec

    # 5. M_future: fixed 25 slots [4*6 vec stats, 1 rot_angle]
    mf = hand_mod.get('M_future') if isinstance(hand_mod.get('M_future'), Mapping) else {}
    fut_vec = np.full(25, np.nan, dtype=np.float64)
    off = 0
    for vk in ('demo_linear_trend_world', 'demo_angular_trend_world', 'object_displacement_world_m', 'object_principal_rot_axis_world'):
        off = _slot_put(fut_vec, off, 6, _vec_list_stats(mf.get(vk), 3))
    _slot_put(fut_vec, off, 1, mf.get('object_rotation_angle_rad'))
    if np.any(np.isfinite(fut_vec)):
        out['M_future'] = fut_vec

    return out


def encode_edge_vector(bundle: Mapping[str, Any]) -> np.ndarray | None:
    """Extract fixed-slot, NaN-masked coordination edge vector ``M_edge`` (30 slots)."""
    edge = bundle.get('M_edge') if isinstance(bundle.get('M_edge'), Mapping) else {}
    if not edge or edge.get('status') == 'single_hand_only':
        return None
    edge_vec = np.full(30, np.nan, dtype=np.float64)
    off = 0
    coop = edge.get('same_object_cooperative') if isinstance(edge.get('same_object_cooperative'), Mapping) else {}
    for sk in ('closed_chain_pose_drift_m', 'virtual_link_internal_force_n', 'load_share_alpha', 'load_share_alpha_rate'):
        off = _slot_put(edge_vec, off, 4, _summary_stats_1d(coop.get(sk)))
    corr = edge.get('spatial_corridor') if isinstance(edge.get('spatial_corridor'), Mapping) else {}
    off = _slot_put(edge_vec, off, 4, _summary_stats_1d(corr.get('min_signed_distance_m')))
    dist_src = corr.get('wrist_origin_distance_m') if corr.get('wrist_origin_distance_m') is not None else corr.get('approach_rate_m_s')
    off = _slot_put(edge_vec, off, 4, _summary_stats_1d(dist_src))
    rate_src = corr.get('wrist_approach_rate_m_s') if corr.get('wrist_approach_rate_m_s') is not None else corr.get('approach_rate_m_s')
    off = _slot_put(edge_vec, off, 4, _summary_stats_1d(rate_src))
    ts = edge.get('temporal_sync') if isinstance(edge.get('temporal_sync'), Mapping) else {}
    off = _slot_put(edge_vec, off, 1, ts.get('kinetic_energy_ratio'))
    _slot_put(edge_vec, off, 1, ts.get('event_phase_lag_s'))
    return edge_vec if np.any(np.isfinite(edge_vec)) else None


def _vector_distance(
    a: np.ndarray | None,
    b: np.ndarray | None,
    scale: np.ndarray | None = None,
) -> float | None:
    """Compute masked L2 RMS distance strictly over matching valid (non-NaN) fixed slots."""
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    if n == 0:
        return None
    va, vb = a[:n], b[:n]
    valid = np.isfinite(va) & np.isfinite(vb)
    if not np.any(valid):
        return None
    diff = va[valid] - vb[valid]
    if scale is not None and len(scale) >= n:
        sc = scale[:n][valid]
        s = np.where(np.isfinite(sc) & (sc > 1e-6), sc, 1.0)
        diff = diff / s
    return float(math.sqrt(float(np.mean(diff * diff))))


@dataclass(frozen=True)
class IndexQueryConfig:
    """Explicit white-box query parameters (zero hidden weights or thresholds)."""

    top_k: int = 4
    modality_weights: Mapping[str, float] | None = None
    enable_reindex_hands: bool = True
    enable_mirror: bool = True
    mirror_matrix: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0),
    )


class MultiModalIndex:
    """White-box continuous multimodal index over pre-filtered eligible records."""

    DEFAULT_WEIGHTS: dict[str, float] = {
        'M_video': 1.0,
        'M_geo': 1.0,
        'M_body': 1.0,
        'M_dyn': 1.0,
        'M_future': 1.0,
        'M_edge': 1.0,
    }

    def __init__(self, normalization_stats: Mapping[str, Any] | None = None) -> None:
        self._norm_stats = dict(normalization_stats or {})

    def _compute_bundle_pair_distance(
        self,
        query_bundle: Mapping[str, Any],
        cand_bundle: Mapping[str, Any],
        weights: Mapping[str, float],
    ) -> tuple[float, dict[str, float | str]]:
        q_hands = query_bundle.get('hands') if isinstance(query_bundle.get('hands'), Mapping) else {}
        c_hands = cand_bundle.get('hands') if isinstance(cand_bundle.get('hands'), Mapping) else {}

        per_mod_acc: dict[str, list[float]] = {
            'M_video': [],
            'M_geo': [],
            'M_body': [],
            'M_dyn': [],
            'M_future': [],
        }

        # Match hands independently by key first, then fallback to single-hand -> bimanual overlap
        matched_pairs: list[tuple[str, str]] = []
        for hq in sorted(q_hands.keys()):
            if hq in c_hands:
                matched_pairs.append((hq, hq))
        if not matched_pairs and q_hands and c_hands:
            for hq in sorted(q_hands.keys()):
                for hc in sorted(c_hands.keys()):
                    matched_pairs.append((hq, hc))

        for hq, hc in matched_pairs:
            qv = encode_hand_modality_vectors(q_hands[hq])
            cv = encode_hand_modality_vectors(c_hands[hc])
            for mk in ('M_video', 'M_geo', 'M_body', 'M_dyn', 'M_future'):
                scale_arr = self._norm_stats.get(mk)
                sc = np.asarray(scale_arr, dtype=np.float64) if isinstance(scale_arr, (list, tuple, np.ndarray)) else None
                d = _vector_distance(qv[mk], cv[mk], sc)
                if d is not None:
                    per_mod_acc[mk].append(d)

        per_mod: dict[str, float | str] = {}
        weighted_sum = 0.0
        weight_total = 0.0
        for mk, vals in per_mod_acc.items():
            if vals:
                d_mean = float(sum(vals) / len(vals))
                per_mod[mk] = round(d_mean, 6)
                w = float(weights.get(mk, 1.0))
                if w > 0.0:
                    weighted_sum += w * d_mean
                    weight_total += w
            else:
                per_mod[mk] = UNKNOWN

        qe = encode_edge_vector(query_bundle)
        ce = encode_edge_vector(cand_bundle)
        de = _vector_distance(qe, ce)
        if de is not None:
            per_mod['M_edge'] = round(de, 6)
            we = float(weights.get('M_edge', 1.0))
            if we > 0.0:
                weighted_sum += we * de
                weight_total += we
        else:
            per_mod['M_edge'] = UNKNOWN

        if weight_total <= 0.0:
            return float('inf'), per_mod
        return round(weighted_sum / weight_total, 6), per_mod

    def search(
        self,
        query_bundle: Mapping[str, Any],
        eligible_records: Sequence[Mapping[str, Any]],
        *,
        config: IndexQueryConfig | None = None,
    ) -> dict[str, Any]:
        """Search pre-filtered eligible records across identity, reindex_hands, and mirror_geometry."""
        cfg = config or IndexQueryConfig()
        weights = dict(self.DEFAULT_WEIGHTS)
        if isinstance(cfg.modality_weights, Mapping):
            for k, v in cfg.modality_weights.items():
                weights[str(k)] = float(v)

        scored: list[dict[str, Any]] = []
        for rec in eligible_records:
            b = rec.get('bundle') if isinstance(rec.get('bundle'), Mapping) else rec
            pool = str(rec.get('pool') or 'quarantine')
            fam_id = str(rec.get('source_video_family_id') or b.get('source_video_family_id') or UNKNOWN)
            bid = str(b.get('bundle_id') or 'mb')

            variants: list[tuple[str, Mapping[str, Any]]] = [('identity', b)]
            c_hands = list((b.get('hands') or {}).keys())
            q_hands = list((query_bundle.get('hands') or {}).keys())
            reindexed_single_map: dict[str, str] | None = None
            if cfg.enable_reindex_hands and len(c_hands) >= 1:
                if len(c_hands) == 2:
                    variants.append(('reindex_hands', reindex_hands(b)))
                elif len(c_hands) == 1 and len(q_hands) >= 1 and c_hands[0] != q_hands[0]:
                    reindexed_single_map = {c_hands[0]: q_hands[0]}
                    variants.append(('reindex_hands', reindex_hands(b, reindexed_single_map)))
            if cfg.enable_mirror:
                m_b = mirror_geometry(b, cfg.mirror_matrix)
                variants.append(('mirror_geometry', m_b))
                if cfg.enable_reindex_hands and len(c_hands) == 2:
                    variants.append(('reindex_and_mirror', mirror_geometry(reindex_hands(b), cfg.mirror_matrix)))
                elif cfg.enable_reindex_hands and reindexed_single_map is not None:
                    variants.append(('reindex_and_mirror', mirror_geometry(reindex_hands(b, reindexed_single_map), cfg.mirror_matrix)))

            best_dist = float('inf')
            best_tie = 1
            best_var = 'identity'
            best_mods: dict[str, float | str] = {}
            best_bundle = b
            q_hand_set = set(q_hands)
            for vname, vb in variants:
                d_val, mod_d = self._compute_bundle_pair_distance(query_bundle, vb, weights)
                vb_hands = set((vb.get('hands') or {}).keys())
                # Prefer direct hand-key overlap on exact distance ties (e.g. single-hand reindex_and_mirror vs mirror_geometry).
                tie = 0 if (q_hand_set and vb_hands and (q_hand_set & vb_hands)) else 1
                if (d_val, tie) < (best_dist, best_tie):
                    best_dist = d_val
                    best_tie = tie
                    best_var = vname
                    best_mods = mod_d
                    best_bundle = vb

            if math.isfinite(best_dist):
                scored.append({
                    'bundle_id': bid,
                    'episode_id': str(b.get('episode_id') or bid),
                    'pool': pool,
                    'source_video_family_id': fam_id,
                    'combined_distance': best_dist,
                    'per_modality_distances': best_mods,
                    'transform_applied': best_var,
                    'bundle': best_bundle,
                    'record': rec,
                    'distance_is_not_success_probability': True,
                })

        scored.sort(key=lambda r: (r['combined_distance'], r['bundle_id']))
        for rank_idx, row in enumerate(scored):
            row['raw_recall_rank'] = rank_idx + 1

        top_k = max(1, int(cfg.top_k))
        return {
            'hits': scored[:top_k],
            'total_candidates_scored': len(scored),
            'modality_weights': weights,
            'distance_is_not_success_probability': True,
        }


__all__ = [
    'HAS_TORCH',
    'IndexQueryConfig',
    'MultiModalIndex',
    'OptionalTorchUnavailableError',
    'VideoStreamEncoder',
    'encode_edge_vector',
    'encode_hand_modality_vectors',
]
