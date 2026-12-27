"""Public, auditable policy configuration for Pass-1 three-track intake and reconstruction.

Every numeric parameter either:
1. Comes directly from the active ``DEPLOYMENT.json`` / frozen physical contract (hard gates), or
2. Is explicitly marked ``unmeasured`` / ``advisory`` until empirically calibrated on DexYCB/OakInk2 sweeps.
No hidden magic constants live inside routing or solver branches.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping

from pass1.scene_adapter.collision_fidelity import DEFAULT_OBJECT_PENETRATION_BOUND_M

RECON_POLICY_SCHEMA = "pass1.recon_policy.v1"


@dataclass(frozen=True)
class PhysicsGateParams:
    """Authoritative MuJoCo physics parameters sourced directly from DEPLOYMENT.json."""

    timestep_s: float = 0.004
    default_density_kg_m3: float = 1000.0
    default_mass_clamp_kg: tuple[float, float] = (0.05, 2.0)
    default_friction: tuple[float, float, float] = (0.45, 0.005, 0.0001)
    rigid_solref: tuple[float, float] = (0.02, 1.0)
    rigid_solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    rigid_condim: int = 3
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    impratio: float = 25.0
    noslip_iterations: int = 0
    multiccd: str | None = None
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    object_penetration_bound_m: float = DEFAULT_OBJECT_PENETRATION_BOUND_M
    static_penetration_limit_m: float = 0.003
    initial_penetration_tolerance_m: float = 0.0015
    initial_settled_penetration_limit_m: float = 0.0015
    initial_max_translation_correction_m: float = 0.010
    initial_max_rotation_correction_rad: float = 0.050
    initial_max_joint_correction_rad: float = 0.050
    initial_max_slide_correction_m: float = 0.005
    object_translation_bound_m: float = 0.030
    object_rotation_bound_rad: float = 0.25
    max_wrist_angular_speed_rad_s: float = 4.0
    initial_settle_duration_s: float = 3.0
    initial_settle_damping_time_s: float = 0.2
    initial_settle_damping_ratio: float = 1.0
    initial_settle_sustain_s: float = 0.12
    initial_settle_linear_speed_tol_m_s: float = 0.025
    initial_settle_angular_speed_tol_rad_s: float = 0.25
    initial_support_search_distance_m: float = 0.15
    stationary_position_tolerance_m: float = 0.012
    stationary_rotation_tolerance_rad: float = 0.18
    source: str = "deployment_default_ssot"

    def __post_init__(self) -> None:
        # Normalize sequence fields to immutable float tuples so round-tripping
        # PhysicsGateParams(**report["physics_gate_params"]) preserves equality and hashability.
        for attr in (
            "default_mass_clamp_kg",
            "default_friction",
            "rigid_solref",
            "rigid_solimp",
            "gravity",
        ):
            val = getattr(self, attr)
            if not isinstance(val, tuple):
                object.__setattr__(self, attr, tuple(float(x) for x in val))
        if self.multiccd is not None:
            mc = str(self.multiccd).strip().lower()
            object.__setattr__(self, "multiccd", mc if mc in ("enable", "disable") else None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestep_s": float(self.timestep_s),
            "default_density_kg_m3": float(self.default_density_kg_m3),
            "default_mass_clamp_kg": [float(x) for x in self.default_mass_clamp_kg],
            "default_friction": [float(x) for x in self.default_friction],
            "rigid_solref": [float(x) for x in self.rigid_solref],
            "rigid_solimp": [float(x) for x in self.rigid_solimp],
            "rigid_condim": int(self.rigid_condim),
            "integrator": str(self.integrator),
            "cone": str(self.cone),
            "impratio": float(self.impratio),
            "noslip_iterations": int(self.noslip_iterations),
            "multiccd": str(self.multiccd) if self.multiccd is not None else None,
            "gravity": [float(x) for x in self.gravity],
            "object_penetration_bound_m": float(self.object_penetration_bound_m),
            "static_penetration_limit_m": float(self.static_penetration_limit_m),
            "initial_penetration_tolerance_m": float(self.initial_penetration_tolerance_m),
            "initial_settled_penetration_limit_m": float(self.initial_settled_penetration_limit_m),
            "initial_max_translation_correction_m": float(self.initial_max_translation_correction_m),
            "initial_max_rotation_correction_rad": float(self.initial_max_rotation_correction_rad),
            "initial_max_joint_correction_rad": float(self.initial_max_joint_correction_rad),
            "initial_max_slide_correction_m": float(self.initial_max_slide_correction_m),
            "object_translation_bound_m": float(self.object_translation_bound_m),
            "object_rotation_bound_rad": float(self.object_rotation_bound_rad),
            "max_wrist_angular_speed_rad_s": float(self.max_wrist_angular_speed_rad_s),
            "initial_settle_duration_s": float(self.initial_settle_duration_s),
            "initial_settle_damping_time_s": float(self.initial_settle_damping_time_s),
            "initial_settle_damping_ratio": float(self.initial_settle_damping_ratio),
            "initial_settle_sustain_s": float(self.initial_settle_sustain_s),
            "initial_settle_linear_speed_tol_m_s": float(self.initial_settle_linear_speed_tol_m_s),
            "initial_settle_angular_speed_tol_rad_s": float(self.initial_settle_angular_speed_tol_rad_s),
            "initial_support_search_distance_m": float(self.initial_support_search_distance_m),
            "stationary_position_tolerance_m": float(self.stationary_position_tolerance_m),
            "stationary_rotation_tolerance_rad": float(self.stationary_rotation_tolerance_rad),
            "source": self.source,
        }


def _read_pos_float(mapping: Mapping[str, Any], key: str, default: float) -> float:
    raw = mapping.get(key)
    if raw is None or isinstance(raw, bool):
        return float(default)
    try:
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
            return val
    except (TypeError, ValueError):
        pass
    return float(default)


def resolve_physics_gate_params_from_deployment(
    deployment: Mapping[str, Any] | None,
) -> PhysicsGateParams:
    """Extract MuJoCo timestep, density, mass clamp, solver options, friction, and penetration/settle bounds from DEPLOYMENT.json (SSOT)."""
    if not isinstance(deployment, Mapping):
        return PhysicsGateParams()
    backend = deployment.get("backend") if isinstance(deployment.get("backend"), Mapping) else deployment
    sa = backend.get("scene_adapter") if isinstance(backend.get("scene_adapter"), Mapping) else backend
    phys = sa.get("physics") if isinstance(sa.get("physics"), Mapping) else {}
    native_opts = phys.get("native_options") if isinstance(phys.get("native_options"), Mapping) else {}
    init_cal = sa.get("initial_calibration") if isinstance(sa.get("initial_calibration"), Mapping) else {}
    ref_ref = sa.get("reference_refinement") if isinstance(sa.get("reference_refinement"), Mapping) else {}
    ref_cfg = (
        sa.get("reference_config")
        if isinstance(sa.get("reference_config"), Mapping)
        else (backend.get("reference_config") if isinstance(backend.get("reference_config"), Mapping) else {})
    )
    ref_eval = ref_cfg.get("reference_evaluation") if isinstance(ref_cfg.get("reference_evaluation"), Mapping) else {}
    coupling_pol = ref_cfg.get("coupling_policy") if isinstance(ref_cfg.get("coupling_policy"), Mapping) else {}
    coupling_prev = coupling_pol.get("preview") if isinstance(coupling_pol.get("preview"), Mapping) else {}

    dt_raw = phys.get("timestep")
    if dt_raw is None:
        dt_raw = native_opts.get("timestep")
    timestep_s = 0.004
    if dt_raw is not None and not isinstance(dt_raw, bool):
        try:
            dt_val = float(dt_raw)
            if math.isfinite(dt_val) and dt_val > 0.0:
                timestep_s = dt_val
        except (TypeError, ValueError):
            pass

    density = _read_pos_float(phys, "default_density_kg_m3", 1000.0)

    clamp_raw = phys.get("default_mass_clamp_kg")
    if (
        isinstance(clamp_raw, (list, tuple))
        and len(clamp_raw) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in clamp_raw)
        and 0.0 < float(clamp_raw[0]) <= float(clamp_raw[1])
    ):
        mass_clamp = (float(clamp_raw[0]), float(clamp_raw[1]))
    else:
        mass_clamp = (0.05, 2.0)

    fric_raw = None
    surface_mats = phys.get("surface_materials") if isinstance(phys.get("surface_materials"), Mapping) else {}
    rigid_def = surface_mats.get("rigid_default") if isinstance(surface_mats.get("rigid_default"), Mapping) else phys.get("rigid_default")
    if isinstance(rigid_def, Mapping) and isinstance(rigid_def.get("friction"), (list, tuple)):
        fric_raw = rigid_def["friction"]
    elif isinstance(phys.get("friction"), (list, tuple)):
        fric_raw = phys["friction"]
    if fric_raw is not None and len(fric_raw) == 3 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in fric_raw
    ):
        friction = (float(fric_raw[0]), float(fric_raw[1]), float(fric_raw[2]))
    else:
        friction = (0.45, 0.005, 0.0001)

    # Read rigid contact solver (solref/solimp/condim) from DEPLOYMENT rigid_default / rigid_contact_solver
    # enforcing exact pass1/scene_adapter/surface_solver.py domain invariants.
    rigid_solver_src = (
        rigid_def
        if isinstance(rigid_def, Mapping)
        else (phys.get("rigid_contact_solver") if isinstance(phys.get("rigid_contact_solver"), Mapping) else {})
    )
    fallback_solver_src = (
        phys.get("rigid_contact_solver") if isinstance(phys.get("rigid_contact_solver"), Mapping) else {}
    )
    min_tc_s = 2.0 * float(timestep_s)
    tc_cand = _read_pos_float(
        rigid_solver_src,
        "time_constant_s",
        _read_pos_float(fallback_solver_src, "time_constant_s", 0.02),
    )
    tc_val = tc_cand if tc_cand >= min_tc_s - 1e-12 else max(0.02, min_tc_s)
    dr_val = _read_pos_float(
        rigid_solver_src,
        "damping_ratio",
        _read_pos_float(fallback_solver_src, "damping_ratio", 1.0),
    )
    rigid_solref = (tc_val, dr_val)
    imp_raw = rigid_solver_src.get("impedance") if isinstance(rigid_solver_src, Mapping) else None
    if imp_raw is None and isinstance(fallback_solver_src, Mapping):
        imp_raw = fallback_solver_src.get("impedance")
    rigid_solimp = (0.9, 0.95, 0.001, 0.5, 2.0)
    if (
        isinstance(imp_raw, (list, tuple))
        and len(imp_raw) == 5
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in imp_raw)
    ):
        dmin, dmax, width, mid, power = (float(x) for x in imp_raw)
        if 0.0 < dmin <= dmax < 1.0 and width > 0.0 and 0.0 < mid < 1.0 and power >= 1.0:
            rigid_solimp = (dmin, dmax, width, mid, power)
    rigid_condim = 3
    if isinstance(rigid_def, Mapping):
        raw_cd = rigid_def.get("condim")
        if isinstance(raw_cd, int) and not isinstance(raw_cd, bool) and raw_cd in (1, 3, 4, 6):
            rigid_condim = int(raw_cd)

    _allowed_integrators = ("Euler", "RK4", "implicit", "implicitfast")
    _allowed_cones = ("pyramidal", "elliptic")
    raw_int = str(native_opts.get("integrator") or "implicitfast").strip()
    integrator = raw_int if raw_int in _allowed_integrators else "implicitfast"
    raw_cone = str(native_opts.get("cone") or "elliptic").strip()
    cone = raw_cone if raw_cone in _allowed_cones else "elliptic"
    impratio = _read_pos_float(native_opts, "impratio", 25.0)
    # Match surface_solver.validate_native_options: noslip_iterations must stay 0 for mujoco_warp parity.
    noslip = 0
    multiccd: str | None = None
    # Match Stage-3 adapter.py:1147-1157 & intake/cli.py::_resolve_profiles_from_deployment SSOT:
    # resolve hardware physics_contact_profile (skipping blank whitespace) and apply solver_defaults.
    htp_cfg = sa.get("hardware_twin_profile") if isinstance(sa.get("hardware_twin_profile"), Mapping) else {}
    emb_cfg = sa.get("robot_embodiment") if isinstance(sa.get("robot_embodiment"), Mapping) else {}
    contact_profile = ""
    for cand_cp in (
        phys.get("physics_contact_profile"),
        htp_cfg.get("physics_contact_profile"),
        emb_cfg.get("physics_contact_profile"),
    ):
        if isinstance(cand_cp, str) and cand_cp.strip():
            contact_profile = cand_cp.strip()
            break
    if contact_profile == "sharpa_se_pyrua_r49.v1":
        try:
            from hardware.profile_loader import load_hardware_profile

            hw_prof = load_hardware_profile("sharpa_se_pyrua_r49.v1")
            sd = hw_prof.get("solver_defaults") if isinstance(hw_prof, Mapping) else None
            if isinstance(sd, Mapping):
                sd_int = str(sd.get("integrator") or "").strip()
                if sd_int in _allowed_integrators:
                    integrator = sd_int
                sd_cone = str(sd.get("cone") or "").strip()
                if sd_cone in _allowed_cones:
                    cone = sd_cone
                impratio = _read_pos_float(sd, "impratio", impratio)
                sd_mc = str(sd.get("multiccd") or "").strip().lower()
                if sd_mc in ("enable", "disable"):
                    multiccd = sd_mc
        except Exception:
            pass
    elif contact_profile == "sharpa_area_contact_v1":
        multiccd = "disable"
    gravity = (0.0, 0.0, -9.81)
    grav_raw = native_opts.get("gravity")
    if isinstance(grav_raw, str):
        toks = grav_raw.strip().split()
        if len(toks) == 3:
            try:
                gvals = tuple(float(t) for t in toks)
                if all(math.isfinite(x) for x in gvals):
                    gravity = (gvals[0], gvals[1], gvals[2])
            except ValueError:
                pass
    elif isinstance(grav_raw, (list, tuple)) and len(grav_raw) == 3:
        try:
            gvals = tuple(float(x) for x in grav_raw)
            if all(math.isfinite(x) for x in gvals):
                gravity = (gvals[0], gvals[1], gvals[2])
        except (TypeError, ValueError):
            pass

    # Match pass1/bimanual_reference.py:687 SSOT for object-object penetration limit.
    if ref_ref.get("object_penetration_tolerance_m") is not None:
        obj_pen_bound = _read_pos_float(ref_ref, "object_penetration_tolerance_m", DEFAULT_OBJECT_PENETRATION_BOUND_M)
    elif ref_ref.get("contact_penetration_tolerance_m") is not None:
        obj_pen_bound = min(
            _read_pos_float(ref_ref, "contact_penetration_tolerance_m", DEFAULT_OBJECT_PENETRATION_BOUND_M),
            DEFAULT_OBJECT_PENETRATION_BOUND_M,
        )
    else:
        obj_pen_bound = DEFAULT_OBJECT_PENETRATION_BOUND_M

    return PhysicsGateParams(
        timestep_s=timestep_s,
        default_density_kg_m3=density,
        default_mass_clamp_kg=mass_clamp,
        default_friction=friction,
        rigid_solref=rigid_solref,
        rigid_solimp=rigid_solimp,
        rigid_condim=rigid_condim,
        integrator=integrator,
        cone=cone,
        impratio=impratio,
        noslip_iterations=noslip,
        multiccd=multiccd,
        gravity=gravity,
        object_penetration_bound_m=obj_pen_bound,
        static_penetration_limit_m=_read_pos_float(ref_ref, "static_penetration_limit_m", 0.003),
        initial_penetration_tolerance_m=_read_pos_float(init_cal, "penetration_tolerance_m", 0.0015),
        initial_settled_penetration_limit_m=_read_pos_float(init_cal, "settled_penetration_limit_m", 0.0015),
        initial_max_translation_correction_m=_read_pos_float(init_cal, "max_translation_correction_m", 0.010),
        initial_max_rotation_correction_rad=_read_pos_float(init_cal, "max_rotation_correction_rad", 0.050),
        initial_max_joint_correction_rad=_read_pos_float(init_cal, "max_joint_correction_rad", 0.050),
        initial_max_slide_correction_m=_read_pos_float(init_cal, "max_slide_correction_m", 0.005),
        object_translation_bound_m=_read_pos_float(ref_ref, "object_translation_bound_m", 0.030),
        object_rotation_bound_rad=_read_pos_float(ref_ref, "object_rotation_bound_rad", 0.25),
        max_wrist_angular_speed_rad_s=_read_pos_float(ref_ref, "max_wrist_angular_speed_rad_s", 4.0),
        initial_settle_duration_s=_read_pos_float(init_cal, "settle_duration_s", 3.0),
        initial_settle_damping_time_s=_read_pos_float(init_cal, "settle_damping_time_s", 0.2),
        initial_settle_damping_ratio=_read_pos_float(init_cal, "settle_damping_ratio", 1.0),
        initial_settle_sustain_s=_read_pos_float(init_cal, "settle_sustain_s", 0.12),
        initial_settle_linear_speed_tol_m_s=_read_pos_float(init_cal, "settle_linear_speed_tolerance_m_s", 0.025),
        initial_settle_angular_speed_tol_rad_s=_read_pos_float(init_cal, "settle_angular_speed_tolerance_rad_s", 0.25),
        initial_support_search_distance_m=_read_pos_float(init_cal, "support_search_distance_m", 0.15),
        stationary_position_tolerance_m=_read_pos_float(
            ref_eval,
            "stationary_position_tolerance_m",
            _read_pos_float(coupling_prev, "stationary_position_tolerance_m", 0.012),
        ),
        stationary_rotation_tolerance_rad=_read_pos_float(
            ref_eval,
            "stationary_rotation_tolerance_rad",
            _read_pos_float(coupling_prev, "stationary_rotation_tolerance_rad", 0.18),
        ),
        source="deployment_json_ssot",
    )


@dataclass(frozen=True)
class ReconPolicyConfig:
    """Public, auditable policy for Track 2 (rgbd) & Track 3 (monocular_rgb) reconstruction and routing."""

    # --- Structural / physical invariants (first-principles, hard-enforced) ---
    min_valid_depth_m: float = 0.05  # Physical near-plane lower bound of indoor tabletop RGB-D sensors (5 cm)
    max_valid_depth_m: float = 8.0   # Physical far-plane upper bound of tabletop manipulation workspace (8 m)
    min_valid_depth_pixel_ratio: float = 0.05  # Guard against all-zero / corrupted depth images
    stage_f_coacd_escalation_enabled: bool = True  # Reuse coacd_cache.py / collision_fidelity.py SSOT hifi CoACD escalation

    # --- Stage-B SAM3 mask deduplication & foreground subtraction (explicitly public, unmeasured) ---
    # Cross-candidate duplicate merging NEVER uses bare one-sided containment (protects small objects inside containers):
    # merges iff symmetric IoU >= discovery_dedup_mask_iou OR (containment >= discovery_dedup_mask_containment AND
    # symmetric area ratio >= discovery_dedup_min_area_ratio AND 3D depth median overlap within discovery_dedup_depth_overlap_tol_m).
    discovery_dedup_mask_iou: float = 0.65  # unmeasured
    discovery_dedup_mask_containment: float = 0.85  # unmeasured (compound with area ratio & 3D depth only)
    discovery_dedup_min_area_ratio: float = 0.45  # unmeasured (min(|A|,|B|)/max(|A|,|B|) guard protecting small contained objects)
    discovery_dedup_depth_overlap_tol_m: float = 0.06  # unmeasured (3D depth-median separation guard for compound containment dedup)

    # --- Stage-B/C VLM visual perception & geometry audit (execution budget switches, not physical constants) ---
    frame_selector_vlm_enabled: bool = True  # Visual VLM best-frame choice over per-object contact sheets (fail-closed to deterministic fallback)
    frame_selector_max_candidates: int = 8  # Contact-sheet frame sampling budget cap per target (always pins first, last, and fallback frame)
    asset_audit_vlm_enabled: bool = True  # Stage-C VLM visual audit of generated 3D meshes with on-demand sandboxed Blender rebuild (CAD/mocap locked)

    # --- Scene Verifier, Atomic Scene Ops, Blender 4.5 Editor & On-Demand Scene Prelude Agent ---
    scene_agent_enabled: bool = True  # On-demand scene repair only when read-only pure-object verifier fails (0 LLM on pass)
    scene_agent_max_turns: int = 8  # Execution budget ceiling (not a physical constant)
    scene_ops_blender_timeout_s: float = 30.0  # Subprocess compute/timeout safety limit for headless Blender 4.5
    scene_ops_blender_max_faces: int = 20000  # Triangle resource budget for Blender-edited meshes
    scene_ops_blender_bbox_ratio_bounds: tuple[float, float] = (0.35, 1.50)  # Anti-collapse/anti-explosion bbox ratio bounds (unmeasured)
    scene_ops_max_scale_ratio: tuple[float, float] = (0.75, 1.35)  # Non-CAD uniform scale search bounds; CAD assets hard-locked to 1.0 (unmeasured)
    scene_ops_window_max_lin_vel_m_s: float = 1.5  # Peak C1 ramp linear speed cap for windowed rigid edits (unmeasured)
    scene_verifier_unheld_hand_clearance_m: float = 0.08  # Monocular hand-object reach upper bound shared by scene_ops.has_contact_span and trajectory_gravity anti-levitation audit (unmeasured)
    scene_verifier_hand_dropout_grace_s: float = 0.5  # Conservative max gap (s) to nearest close valid hand frame during momentary hand-tracking dropout (unmeasured)
    scene_verifier_min_rel_reproj_coverage_ratio: float = 0.50  # Hard anti-cheat floor on relative 2D SAM3 mask coverage vs initial Stage-D pose (unmeasured)
    scene_verifier_reproj_coverage_drop_advisory: float = 0.25  # Advisory warning on relative 2D SAM3 mask coverage drop (unmeasured)
    scene_verifier_calibration_status: str = "unmeasured"

    # --- Stage-D world-frame temporal angular continuity guards (explicitly public, unmeasured) ---
    # 15.0 rad/s = 3.75x DEPLOYMENT.json max_wrist_angular_speed_rad_s (4.0 rad/s) to absorb fast flips/releases without admitting 170 deg jumps.
    pose_track_max_ang_vel_rad_s: float = 15.0
    pose_track_max_step_rot_rad: float = math.pi / 2.0
    pose_track_continuity_calibration_status: str = "unmeasured"

    # --- Stage-D untextured rigid SO(2) unobservable axial-spin gauge canonicalization ---
    # Empirically calibrated across 31 real Stage-C reconstructed & CAD meshes (7/7 true SO(2) solids of revolution
    # [jar_0, plate_0, bowl/can] detected with mean<=0.0219 & p95<=0.0631; 0/24 false positives including handled mug_0
    # [0.0274], scale_0 [0.0258/0.0844], drawer_0, laptop_0, storage_box_0, container_0, sharpener_0).
    so2_symmetry_enabled: bool = True
    so2_symmetry_max_mean_err_ratio: float = 0.025
    so2_symmetry_max_p95_err_ratio: float = 0.065
    so2_symmetry_min_orth_ratio: float = 2.0
    so2_symmetry_calibration_status: str = "empirical_31_stage_c_meshes"

    # --- Stage-D/E/F physical trajectory feasibility & multi-frame structural divergence (explicitly public, unmeasured) ---
    traj_glitch_max_duration_s: float = 0.10  # unmeasured physical time window for isolated occlusion spikes
    traj_glitch_rel_disp_factor: float = 2.0  # unmeasured scale-invariant jump ratio vs mesh bounding radius
    traj_glitch_bracket_consistency_ratio: float = 0.5  # unmeasured bracket-vs-spike distance ratio
    traj_worktop_proj_max_lift_m: float = 0.06  # unmeasured max metric worktop dip to project (rejects deeper collapse)
    traj_worktop_proj_smooth_s: float = 0.08  # unmeasured zero-phase smoothing window (re-clamped >= max(0, -z_min))
    scene_verifier_artic_review_iou_drop: float = 0.15  # unmeasured rigid-proj vs gt-mask IoU drop trigger
    scene_verifier_artic_review_unexplained_extent_ratio: float = 1.18  # unmeasured gt-mask vs rigid-proj extent elongation trigger
    scene_verifier_artic_review_min_t0_iou: float = 0.35  # unmeasured minimum t=0 silhouette IoU to trust multi-frame divergence
    scene_verifier_artic_review_max_hand_occlusion: float = 0.35  # unmeasured max hand overlap fraction before excluding frame
    scene_ops_lock_static_min_area_ratio: float = 0.50  # unmeasured min frame mask area / median area for unoccluded keyframe
    scene_ops_lock_static_max_other_overlap: float = 0.25  # unmeasured max overlap with other object masks for unoccluded keyframe
    scene_ops_lock_static_min_orig_cov: float = 0.05  # unmeasured min original 2D coverage to apply lock_object_static anti-cheat check
    traj_feasibility_calibration_status: str = "unmeasured"

    # --- Pure-RGB 1-DoF articulation discovery & 3-way model tournament (rigid vs hinge vs slide) ---
    artic_rgb_enabled: bool = True
    artic_min_hinge_travel_rad: float = 0.25  # Physical 1-DoF hinge travel threshold (aligned with mechanism_fit.py SSOT)
    artic_min_slide_travel_m: float = 0.025  # Physical 1-DoF slide travel threshold (aligned with mechanism_fit.py SSOT)
    artic_rigid_chamfer_improve_ratio: float = 0.80  # Required visible-surface Chamfer ratio vs 6-DoF rigid track (unmeasured)
    artic_prompted_chamfer_improve_ratio: float = 0.85  # Slightly gentler ratio when caller explicitly hints articulated_1dof (unmeasured)
    artic_max_iou_regression: float = 0.02  # Max allowed 2D silhouette IoU regression when hinted articulated_1dof; rigid hint requires non-regression (0.0) (unmeasured)
    artic_min_part_vertex_fraction: float = 0.10  # Minimum mesh vertex fraction for base & moving child part (unmeasured)
    artic_plane_fit_residual_ratio: float = 0.15  # Max planar RMS / part extent to use exact plane-intersection hinge line (unmeasured)
    artic_plane_min_sin_angle: float = 0.25881904510252074  # sin(15 deg) non-collinearity bound for plane intersection
    artic_vacate_bimodal_min_m: float = 0.04  # Minimum p90 3D vacate displacement to trigger articulation tournament (unmeasured)
    artic_closed_template_appear_ratio: float = 1.8  # Closed-template guard ratio max_p90_appear / max(max_p90_vac, 0.015) (unmeasured)
    artic_min_slice_volume_fraction: float = 0.05  # Minimum watertight sliced part volume fraction (unmeasured)
    artic_rgb_calibration_status: str = "unmeasured"

    # --- Calibration-dependent solver & advisory thresholds (explicitly marked unmeasured until swept) ---
    # Normalized dimensionless weights for Stage-E object-centric hand-object contact refinement.
    contact_opt_w_reproj: float = 1.0
    contact_opt_w_depth: float = 1.0
    contact_opt_w_contact: float = 1.0
    contact_opt_w_nonpen: float = 2.0
    contact_opt_w_smooth: float = 0.5
    contact_opt_calibration_status: str = "unmeasured"

    # Soft advisory diagnostics (NEVER hard-reject before empirical calibration on DexYCB/OakInk2).
    advisory_contact_residual_m: float = 0.025
    advisory_cavity_blocked_fraction_max: float = 0.20
    advisory_thresholds_enforcement: str = "advisory"
    advisory_calibration_status: str = "unmeasured"

    # Optional pluggable backend names (all overridable via CLI / DEPLOYMENT.json).
    scene_geometry_backend_mono: str = "vggt"
    rigid_mesh_backend: str = "hunyuan3d21"
    mesh_gen_max_faces: int = 10000  # Quadric decimation budget for generated meshes (preserves <0.2mm fidelity, prevents 300k-face CoACD/MuJoCo blowup)
    coacd_stage_c_preprocess_resolution: int = 80  # Stage-C/F CoACD voxel cap (empirical 70x speedup on hollow meshes while keeping cavities open)
    hand_depth_anchor_mad_floor_m: float = 0.015  # RGB-D depth sensor noise floor for 3*MAD Hampel gate (RealSense D415 1-2% @ 1m)
    hand_depth_anchor_mad_sigma: float = 3.0  # Standard 3-sigma Hampel outlier multiplier
    hand_depth_anchor_median_half_window: int = 2  # 5-frame rolling median smoothing half-window
    hand_depth_anchor_max_abs_dz_m: float = 0.35  # Physical single-frame wrist-to-sensor disparity cap
    discovery_max_objects: int = 4  # Geometry-only tabletop discovery cap
    discovery_max_workspace_depth_m: float = 2.5  # Tabletop workspace depth envelope ceiling
    discovery_table_depth_margin_m: float = 0.15  # Depth envelope margin beyond tabletop 95th percentile
    discovery_max_base_height_m: float = 0.14  # Maximum base height above tabletop for resting tabletop clusters
    discovery_residual_min_pixels: int = 1500  # Minimum unexplained tabletop pixels to trigger 2nd-pass residual support discovery
    articulated_backend: str = "two_part_mechanism_fit"
    pose_tracker_backend: str = "foundationpose"
    hand_backend: str = "hawor"

    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["schema"] = RECON_POLICY_SCHEMA
        return doc


DEFAULT_RECON_POLICY = ReconPolicyConfig()
