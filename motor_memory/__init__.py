"""Pluggable Multimodal Motor Memory (default mode='off' with zero runtime overhead)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

from .advisor import (
    ALLOWED_OPERATORS,
    MAX_CHAT_HINT_TOKENS,
    AdvisoryDecision,
    MemoryAdvisor,
    MemoryWorkbenchFacade,
    OperatorValidationError,
    execute_declarative_composition,
    validate_operator_plan,
)
from .capture import (
    UNKNOWN,
    CausalTransition,
    PicklableWorkerCompressor,
    WorkerTraceCaptureBuffer,
    align_causal_transitions,
    build_micro_bundle,
    extract_micro_bundle_worker_entry,
    make_worker_trace_compressor,
)
from .daemon_prefetch import MotorMemoryPrefetchWorker, make_daemon_prefetch_factory
from .eligibility import (
    POOL_DIAGNOSTIC,
    POOL_NEGATIVE,
    POOL_POSITIVE,
    POOL_QUARANTINE,
    EligibilityDecision,
    SelfVerificationForbiddenError,
    eligibility_from_goal_record,
    evaluate_eligibility,
    strictest_pool,
)
from .index import (
    HAS_TORCH,
    IndexQueryConfig,
    MultiModalIndex,
    OptionalTorchUnavailableError,
    VideoStreamEncoder,
    encode_edge_vector,
    encode_hand_modality_vectors,
)
from .store import (
    MotorMemoryStore,
    canonicalize_family_id,
    extract_family_lineage,
    is_same_video_family,
)
from .transforms import (
    mirror_geometry,
    reindex_hands,
    transform_axial_vector,
    transform_polar_vector,
    transform_quaternion_wxyz,
    transform_rotation_matrix,
    transform_wrench6,
    validate_mirror_matrix,
)

VALID_MODES: tuple[str, ...] = ('off', 'shadow', 'assist')


@dataclass(frozen=True)
class MotorMemoryConfig:
    """Explicit public configuration for Multimodal Motor Memory (default ``mode='off'``)."""

    mode: Literal['off', 'shadow', 'assist'] = 'off'
    storage_root: str | Path | None = None
    run_root: str | Path | None = None
    run_id: str = 'default_run'
    snapshot_id: str | None = None
    source_video_family_id: str = UNKNOWN
    # Explicit resource / compute budgets (never pass/fail thresholds)
    top_k: int = 4
    max_hint_tokens: int = MAX_CHAT_HINT_TOKENS
    max_capture_entries: int = 256
    max_window_steps: int = 128
    video_device: str = 'cpu'
    video_max_threads: int = 2
    review_timeout_s: float = 15.0
    max_queue_size: int = 32
    node_bin: str | None = None
    kinematic_mirror_map: Mapping[str, Any] | None = None
    provider: str | None = None
    model: str | None = None
    thinking: str | None = None
    auth_path: str | Path | None = None
    models_path: str | Path | None = None
    credential_path: str | Path | None = None
    base_url: str | None = None
    api: str | None = None

    def __post_init__(self) -> None:
        m = str(self.mode or 'off').strip().lower()
        if m not in VALID_MODES:
            raise ValueError(f'MotorMemoryConfig.mode must be one of {VALID_MODES}, got {self.mode!r}')
        object.__setattr__(self, 'mode', m)
        if str(self.video_device).strip().lower() != 'cpu':
            raise ValueError('MotorMemoryConfig.video_device must remain "cpu" to avoid GPU 0 contention')


class MotorMemoryRuntime:
    """Lifecycle handle managing optional hook registration & teardown."""

    def __init__(
        self,
        config: MotorMemoryConfig,
        *,
        active: bool,
        store: MotorMemoryStore | None = None,
        capture_buffer: WorkerTraceCaptureBuffer | None = None,
        advisor: MemoryAdvisor | None = None,
        prefetch_worker: MotorMemoryPrefetchWorker | None = None,
        compressor_cb: Callable[..., Any] | None = None,
        compressor_spec: tuple[str, str, Any] | None = None,
        result_handler: Callable[..., Any] | None = None,
        extension_name: str = 'memory',
    ) -> None:
        self.config = config
        self.active = bool(active)
        self.store = store
        self.capture_buffer = capture_buffer
        self.advisor = advisor
        self.prefetch_worker = prefetch_worker
        self._compressor_cb = compressor_cb
        self._compressor_spec = compressor_spec
        self._result_handler = result_handler
        self._extension_name = extension_name
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self.active:
            return
        import workbench.native_eval as native_eval
        from workbench.context import unregister_context_extension

        unregister_context_extension(self._extension_name)
        if self._compressor_cb is not None:
            native_eval.unregister_worker_trace_compressor(self._compressor_cb)
        if self._compressor_spec is not None:
            unreg_spec = getattr(native_eval, 'unregister_worker_trace_compressor_spec', None)
            if callable(unreg_spec):
                unreg_spec(self._compressor_spec[0], self._compressor_spec[1])
        if self._result_handler is not None:
            unreg_rh = getattr(native_eval, 'unregister_worker_trace_result_handler', None)
            if callable(unreg_rh):
                unreg_rh(self._result_handler)
        if self.prefetch_worker is not None:
            self.prefetch_worker.stop()

    def __enter__(self) -> 'MotorMemoryRuntime':
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def install_motor_memory(
    config: MotorMemoryConfig | None = None,
    *,
    domain_daemon: Any = None,
    domain_tools: Any = None,
    review_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> MotorMemoryRuntime:
    """Install motor_memory hooks into Workbench/Harness ONLY when ``config.mode != 'off'``.

    When ``mode == 'off'``, returns immediately with ZERO hook registration, ZERO disk writes,
    ZERO background threads, and ZERO context injection.
    """
    cfg = config or MotorMemoryConfig()
    if cfg.mode == 'off':
        return MotorMemoryRuntime(cfg, active=False)

    if cfg.storage_root is None:
        raise ValueError('MotorMemoryConfig.storage_root is required when mode != "off"')

    import workbench.native_eval as native_eval
    from workbench.context import register_context_extension

    store = MotorMemoryStore(
        storage_root=cfg.storage_root,
        run_root=cfg.run_root,
        run_id=cfg.run_id,
    )
    capture_buffer = WorkerTraceCaptureBuffer(
        max_entries=cfg.max_capture_entries,
        max_window_steps=cfg.max_window_steps,
        source_video_family_id=cfg.source_video_family_id,
        episodic_dir=store.episodic_dir,
        run_id=cfg.run_id,
        on_bundle=lambda b: store.store_episodic(b, run_id=cfg.run_id),
    )
    worker_config = {
        'storage_root': str(store.storage_root),
        'run_root': str(store.run_root),
        'episodic_dir': str(store.episodic_dir),
        'run_id': cfg.run_id,
        'source_video_family_id': cfg.source_video_family_id,
        'max_window_steps': int(cfg.max_window_steps),
    }

    compressor_cb: Callable[..., Any] | None = None
    compressor_spec: tuple[str, str, Any] | None = None
    result_handler: Callable[..., Any] | None = None
    reg_spec_fn = getattr(native_eval, 'register_worker_trace_compressor_spec', None)
    reg_rh_fn = getattr(native_eval, 'register_worker_trace_result_handler', None)
    if callable(reg_spec_fn):
        compressor_spec = reg_spec_fn(
            'motor_memory.capture',
            'extract_micro_bundle_worker_entry',
            worker_config,
        )
        if callable(reg_rh_fn):
            def _handle_worker_outputs(outputs: Any, _res_meta: Mapping[str, Any]) -> None:
                for item in outputs:
                    if isinstance(item, Mapping) and ('bundle_id' in item or 'micro_bundle' in item or 'episodic_path' in item):
                        capture_buffer.ingest_worker_result(item)

            result_handler = _handle_worker_outputs
            reg_rh_fn(result_handler)
    else:
        compressor_cb = PicklableWorkerCompressor(worker_config)
        native_eval.register_worker_trace_compressor(compressor_cb)

    advisor = MemoryAdvisor(
        store=store,
        snapshot_id=cfg.snapshot_id,
        source_video_family_id=cfg.source_video_family_id,
        max_hint_tokens=cfg.max_hint_tokens,
        review_timeout_s=cfg.review_timeout_s,
        node_bin=cfg.node_bin,
        review_fn=review_fn,
        kinematic_mirror_map=cfg.kinematic_mirror_map,
        provider=cfg.provider,
        model=cfg.model,
        thinking=cfg.thinking,
        auth_path=cfg.auth_path,
        models_path=cfg.models_path,
        credential_path=cfg.credential_path,
        base_url=cfg.base_url,
        api=cfg.api,
    )

    prefetch_worker: MotorMemoryPrefetchWorker | None = None
    target_daemon = domain_daemon if domain_daemon is not None else domain_tools
    if target_daemon is not None and callable(getattr(target_daemon, 'register_background_worker', None)):
        prefetch_worker = target_daemon.register_background_worker(
            'motor_memory_prefetch',
            make_daemon_prefetch_factory(
                advisor=advisor,
                mode=cfg.mode,
                max_queue_size=cfg.max_queue_size,
            ),
        )

    register_context_extension(
        'memory',
        lambda ctx: MemoryWorkbenchFacade(
            mode=cfg.mode,
            advisor=advisor,
            context=ctx,
            prefetch_worker=prefetch_worker,
        ),
    )

    return MotorMemoryRuntime(
        cfg,
        active=True,
        store=store,
        capture_buffer=capture_buffer,
        advisor=advisor,
        prefetch_worker=prefetch_worker,
        compressor_cb=compressor_cb,
        compressor_spec=compressor_spec,
        result_handler=result_handler,
    )


__all__ = [
    'ALLOWED_OPERATORS',
    'AdvisoryDecision',
    'CausalTransition',
    'EligibilityDecision',
    'HAS_TORCH',
    'IndexQueryConfig',
    'MAX_CHAT_HINT_TOKENS',
    'MemoryAdvisor',
    'MemoryWorkbenchFacade',
    'MotorMemoryConfig',
    'MotorMemoryPrefetchWorker',
    'MotorMemoryRuntime',
    'MotorMemoryStore',
    'MultiModalIndex',
    'OperatorValidationError',
    'OptionalTorchUnavailableError',
    'POOL_DIAGNOSTIC',
    'POOL_NEGATIVE',
    'POOL_POSITIVE',
    'POOL_QUARANTINE',
    'PicklableWorkerCompressor',
    'SelfVerificationForbiddenError',
    'UNKNOWN',
    'VALID_MODES',
    'VideoStreamEncoder',
    'WorkerTraceCaptureBuffer',
    'align_causal_transitions',
    'build_micro_bundle',
    'canonicalize_family_id',
    'eligibility_from_goal_record',
    'encode_edge_vector',
    'encode_hand_modality_vectors',
    'evaluate_eligibility',
    'execute_declarative_composition',
    'extract_family_lineage',
    'extract_micro_bundle_worker_entry',
    'install_motor_memory',
    'is_same_video_family',
    'make_daemon_prefetch_factory',
    'make_worker_trace_compressor',
    'mirror_geometry',
    'reindex_hands',
    'strictest_pool',
    'transform_axial_vector',
    'transform_polar_vector',
    'transform_quaternion_wxyz',
    'transform_rotation_matrix',
    'transform_wrench6',
    'validate_mirror_matrix',
    'validate_operator_plan',
]
