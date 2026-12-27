"""Two-level deterministic fidelity router (SSOT):
  Level 1 (pre-Pass-1): chooses track ``mocap`` | ``rgbd`` | ``monocular_rgb`` + partial-asset stage skips.
  Level 2 (pre-Pass-2): chooses handoff ``rejected_pre_pass2`` | ``pass1_direct_free_replay`` |
                        ``pass2_standard`` | ``pass2_monocular_guarded``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .inspect import InputCapabilities
from .policy import DEFAULT_RECON_POLICY, ReconPolicyConfig

INTAKE_RECEIPT_SCHEMA = "pass1.intake.routing_receipt.v1"
TRACK_NAMES = ("mocap", "rgbd", "monocular_rgb")
HANDOFF_ROUTES = (
    "rejected_pre_pass2",
    "pass1_direct_free_replay",
    "pass2_standard",
    "pass2_monocular_guarded",
)


class IntakeContractError(ValueError):
    """Raised on fail-closed intake contract or tier mismatch (never silent downgrade)."""


@dataclass(frozen=True)
class TrackDecision:
    """Level-1 routing decision before entering Pass-1 reconstruction."""

    track: str  # "mocap" | "rgbd" | "monocular_rgb"
    requested_track: str
    evidence_tier: str  # mirrors track
    modality: str  # "mocap" | "rgbd" | "rgb"
    input_source_mode: str  # "optional_mocap_frontend" | "rgbd_frontend" | "monocular_rgb_frontend"
    depth_source: str  # "none_mocap" | "metric_rgbd_sensor" | "monocular_estimated"
    skipped_stages: tuple[str, ...]
    partial_asset_elevations: tuple[str, ...]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HandoffDecision:
    """Level-2 routing decision before entering Pass-1 Stage-3/4 & Pass-2."""

    route: str  # one of HANDOFF_ROUTES
    track: str
    stage3_mode: str | None  # "privileged_rehearsal" | "geometric_init_v1" | None (rejected)
    admitted_to_pass2: bool
    hard_gate_failures: tuple[str, ...]
    advisory_warnings: tuple[str, ...]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_pass1_track(
    caps: InputCapabilities,
    *,
    requested_track: str = "auto",
) -> TrackDecision:
    """Select the Pass-1 track deterministically from physical sensor & asset capabilities.

    - ``auto`` selects the highest physically supported tier: ``mocap`` > ``rgbd`` > ``monocular_rgb``.
    - Explicit ``mocap`` or ``rgbd`` FAILS CLOSED if mandatory channels are absent (never silently downgrades!).
    """
    req = str(requested_track or "auto").strip().lower()
    if req not in ("auto", *TRACK_NAMES):
        raise IntakeContractError(f"Unsupported --track {requested_track!r}; expected one of ('auto', {TRACK_NAMES})")

    can_mocap = bool(caps.has_mocap_poses and caps.has_mocap_hands and not caps.missing_for_mocap)
    can_rgbd = bool(
        (caps.has_rgb_video or caps.has_rgb_frames)
        and caps.has_metric_depth
        and caps.has_intrinsics_k
        and not caps.missing_for_rgbd
    )
    can_mono = bool(caps.has_rgb_video or caps.has_rgb_frames)

    if req == "mocap":
        if not can_mocap:
            raise IntakeContractError(
                f"Explicit --track mocap rejected (fail-closed): missing {list(caps.missing_for_mocap)} in {caps.input_path}"
            )
        chosen = "mocap"
    elif req == "rgbd":
        if not can_rgbd:
            raise IntakeContractError(
                f"Explicit --track rgbd rejected (fail-closed): missing {list(caps.missing_for_rgbd)} in {caps.input_path}"
            )
        chosen = "rgbd"
    elif req == "monocular_rgb":
        if not can_mono:
            raise IntakeContractError(
                f"Explicit --track monocular_rgb rejected (fail-closed): no RGB video or frames in {caps.input_path}"
            )
        chosen = "monocular_rgb"
    else:
        if can_mocap:
            chosen = "mocap"
        elif can_rgbd:
            chosen = "rgbd"
        elif can_mono:
            chosen = "monocular_rgb"
        else:
            raise IntakeContractError(
                f"Cannot route input {caps.input_path!r} (kind={caps.input_kind!r}): "
                "requires a canonical mocap clip, an RGB-D capture (RGB+depth+K), or an RGB video."
            )

    skipped: list[str] = []
    elevations: list[str] = []
    if chosen == "mocap":
        skipped.extend(["scene_geometry", "object_discovery", "asset_generation", "pose_tracking", "hand_estimation"])
        return TrackDecision(
            track="mocap",
            requested_track=req,
            evidence_tier="mocap",
            modality="mocap",
            input_source_mode="optional_mocap_frontend",
            depth_source="none_mocap",
            skipped_stages=tuple(skipped),
            partial_asset_elevations=tuple(elevations),
            rationale="Verified metric 3D object SE(3) + 3D hand tracks present; direct Track-1 mocap pass-through.",
        )

    if caps.supplied_mesh_entities:
        elevations.append(f"supplied_meshes:{','.join(caps.supplied_mesh_entities)}")
        skipped.append("asset_generation_for_supplied_entities")
    if caps.has_table_height_prior:
        elevations.append("table_height_prior")
    if caps.has_intrinsics_k and chosen == "monocular_rgb":
        elevations.append("calibrated_intrinsics_k")
    if caps.has_camera_extrinsics:
        elevations.append("camera_extrinsics")

    if chosen == "rgbd":
        return TrackDecision(
            track="rgbd",
            requested_track=req,
            evidence_tier="rgbd",
            modality="rgbd",
            input_source_mode="rgbd_frontend",
            depth_source="metric_rgbd_sensor",
            skipped_stages=tuple(skipped),
            partial_asset_elevations=tuple(elevations),
            rationale=(
                f"Metric RGB-D depth ({caps.depth_unit or 'unknown'}) + intrinsics K detected "
                f"(adapter={caps.rgbd_adapter_name}); routing to Track-2 RGB-D reconstruction."
            ),
        )

    return TrackDecision(
        track="monocular_rgb",
        requested_track=req,
        evidence_tier="monocular_rgb",
        modality="rgb",
        input_source_mode="monocular_rgb_frontend",
        depth_source="monocular_estimated",
        skipped_stages=tuple(skipped),
        partial_asset_elevations=tuple(elevations),
        rationale="Monocular RGB input without metric depth or mocap; routing to Track-3 monocular reconstruction + MuJoCo physics-in-the-loop verification.",
    )


def evaluate_pass2_handoff(
    *,
    track: str,
    physics_receipt: Mapping[str, Any] | None,
    free_replay_result: Mapping[str, Any] | None = None,
    force_pass2: bool = False,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> HandoffDecision:
    """Level-2 pre-Pass-2 quality & fidelity gate (SSOT).

    Hard-rejects ONLY on first-principles physical / structural failures (finite geometry,
    positive inertia, non-exploding T=0 settle, valid joint axis/limits, non-zero hand-object interaction).
    Uncalibrated soft metrics emit ``advisory_warnings`` without falsely rejecting valid clips.
    """
    if track not in TRACK_NAMES:
        raise IntakeContractError(f"Unknown track {track!r}; expected one of {TRACK_NAMES}")

    hard_failures: list[str] = []
    advisories: list[str] = []

    pr = physics_receipt if isinstance(physics_receipt, Mapping) else {}
    if track in ("rgbd", "monocular_rgb"):
        if not pr:
            hard_failures.append("missing_physics_verification_receipt")
        else:
            for item in pr.get("hard_failures") or ():
                hard_failures.append(str(item))
            if pr.get("hard_passed") is False and not (pr.get("hard_failures") or ()):
                hard_failures.append("physics_hard_gate_failed")
            for warn in pr.get("advisory_warnings") or ():
                advisories.append(str(warn))
            if pr.get("has_contact_span") is False:
                hard_failures.append("zero_hand_object_contact_span")
    else:
        # Track 1 (mocap) still surfaces any explicit structural/ballistic hard failure if provided.
        for item in pr.get("hard_failures") or ():
            hard_failures.append(str(item))
        for warn in pr.get("advisory_warnings") or ():
            advisories.append(str(warn))

    if hard_failures:
        return HandoffDecision(
            route="rejected_pre_pass2",
            track=track,
            stage3_mode=None,
            admitted_to_pass2=False,
            hard_gate_failures=tuple(hard_failures),
            advisory_warnings=tuple(advisories),
            rationale=f"Rejected before Pass-2 due to {len(hard_failures)} physical/structural hard failure(s): {', '.join(hard_failures[:4])}.",
        )

    # Optional Level-1 fast path: if verified unaided MuJoCo free replay (using bimanual_replay + frozen final_review SSOT)
    # already passed 100% of acceptance criteria and caller did not force Pass-2.
    if (
        not force_pass2
        and track in ("mocap", "rgbd")
        and isinstance(free_replay_result, Mapping)
        and free_replay_result.get("verified_ssot_replay") is True
        and free_replay_result.get("passed") is True
    ):
        return HandoffDecision(
            route="pass1_direct_free_replay",
            track=track,
            stage3_mode="privileged_rehearsal" if track == "mocap" else "geometric_init_v1",
            admitted_to_pass2=False,
            hard_gate_failures=(),
            advisory_warnings=tuple(advisories),
            rationale="Unaided MuJoCo replay verified via SSOT evaluation contract; zero Pass-2 repair needed.",
        )

    if track == "monocular_rgb":
        return HandoffDecision(
            route="pass2_monocular_guarded",
            track=track,
            stage3_mode="geometric_init_v1",
            admitted_to_pass2=True,
            hard_gate_failures=(),
            advisory_warnings=tuple(advisories),
            rationale=(
                "Monocular RGB reconstruction passed MuJoCo physics-in-the-loop verification; "
                "admitted to Pass-2 via geometric_init_v1 with explicit monocular_inferred uncertainty provenance."
            ),
        )

    return HandoffDecision(
        route="pass2_standard",
        track=track,
        stage3_mode="privileged_rehearsal" if track == "mocap" else "geometric_init_v1",
        admitted_to_pass2=True,
        hard_gate_failures=(),
        advisory_warnings=tuple(advisories),
        rationale=(
            f"Track {track!r} passed physical preflight; admitted to standard Pass-1 Stage 3->4 -> Pass-2 pipeline."
        ),
    )
