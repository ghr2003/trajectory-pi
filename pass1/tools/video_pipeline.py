"""Run both Astra passes on one explicit RGB source, or take over a paused RGB run."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parents[1]
VALID_GLOBAL_HAND_PLANS = ('llm_refined', 'auto_geometry', 'staging_director')
DEFAULT_GLOBAL_HAND_PLAN = 'llm_refined'
VALID_RETARGET_MODES = ('auto', 'contact_28dof', 'legacy_video')
VALID_STAGE3_MODES = ('privileged_rehearsal', 'geometric_init_v1')
PASS1_PRODUCTION_CONFIG_FILENAME = 'PASS1_PRODUCTION_CONFIG.json'
# Public configurable M1 Staging Director defaults (SPEC.md §3 / IMPLEMENTATION_PLAN_V1_AUTONOMOUS.md).
STAGING_DIRECTOR_DEFAULT_MAX_TURNS = 20
DEFAULT_KEY_PROCESS_OFFSET_S = 0.12


def resolve_pass1_production_config(
    *,
    global_hand_plan: str | None = None,
    retarget_mode: str | None = None,
    stage3_mode: str | None = None,
) -> dict:
    """Resolve orthogonal (global_hand_plan, retarget_mode, stage3_mode) production settings."""
    eff_plan = DEFAULT_GLOBAL_HAND_PLAN if global_hand_plan is None else str(global_hand_plan).strip()
    if eff_plan not in VALID_GLOBAL_HAND_PLANS:
        raise ValueError(
            f'Invalid global_hand_plan {global_hand_plan!r}; expected one of {VALID_GLOBAL_HAND_PLANS}'
        )
    eff_rt = str(retarget_mode).strip() if retarget_mode is not None else None
    if eff_rt is not None and eff_rt not in VALID_RETARGET_MODES:
        raise ValueError(f'Invalid retarget_mode {retarget_mode!r}; expected one of {VALID_RETARGET_MODES}')
    eff_s3 = str(stage3_mode).strip() if stage3_mode is not None else None
    if eff_s3 is not None and eff_s3 not in VALID_STAGE3_MODES:
        raise ValueError(f'Invalid stage3_mode {stage3_mode!r}; expected one of {VALID_STAGE3_MODES}')
    if eff_plan in ('auto_geometry', 'staging_director'):
        if eff_rt is None:
            eff_rt = 'contact_28dof'
        if eff_s3 is None:
            eff_s3 = 'geometric_init_v1'
    return dict(
        global_hand_plan=eff_plan,
        retarget_mode=eff_rt,
        stage3_mode=eff_s3,
    )


def compute_pass1_code_version(project: Path | None = None) -> str:
    base = Path(project).resolve() if project is not None else HERE
    h = hashlib.sha256()
    file_groups = (
        ('tools/video_pipeline.py',),
        ('tools/windowed_pass1_driver.py',),
        ('pi/pass1_remote.py',),
        ('code/pipeline/scene_adapter/adapter.py', 'pipeline/scene_adapter/adapter.py'),
        ('code/pipeline/scene_adapter/contact_retarget_pass1.py', 'pipeline/scene_adapter/contact_retarget_pass1.py'),
        ('code/pipeline/bimanual_reference.py', 'pipeline/bimanual_reference.py'),
        ('code/pipeline/semantic_pass1.py', 'pipeline/semantic_pass1.py'),
        ('code/operation_library_v1/library/contact_retarget_28dof.py', 'operation_library_v1/library/contact_retarget_28dof.py'),
        ('code/operation_library_v1/library/coupling_modes.py', 'operation_library_v1/library/coupling_modes.py'),
        ('tools/prepare_from_pass1.py',),
    )
    for group in file_groups:
        for rel in group:
            p = base / rel
            if p.is_file():
                h.update(group[0].encode('utf-8'))
                h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode('utf-8'))
                break
    return h.hexdigest()


def validate_auto_geometry_submission(submission):
    """Fail closed with a clear RuntimeError if synchronous Plan C auto_geometry did not publish."""
    if not isinstance(submission, dict):
        raise RuntimeError(
            f'Plan C auto_geometry failed: expected dict submission payload, got {type(submission).__name__}'
        )
    req = submission.get('trajectory_request')
    published_ok = submission.get('published') is True
    status_ok = submission.get('status') == 'published'
    req_ok = isinstance(req, dict) and isinstance(req.get('path'), str) and bool(req['path'].strip())
    if not (published_ok and status_ok and req_ok):
        reason = submission.get('reason')
        if not isinstance(reason, str) or not reason.strip():
            reason = str(submission.get('status') or 'auto_geometry_did_not_publish')
        raise RuntimeError(
            f"Plan C auto_geometry failed (status={submission.get('status')!r}, "
            f"published={submission.get('published')!r}): {reason}"
        )
    return submission


def validate_staging_director_submission(submission):
    """Fail closed with a clear RuntimeError if staging_director did not publish honestly."""
    if not isinstance(submission, dict):
        raise RuntimeError(
            f'staging_director failed: expected dict submission payload, got {type(submission).__name__}'
        )
    req = submission.get('trajectory_request')
    status_ok = submission.get('status') == 'published'
    req_ok = isinstance(req, dict) and isinstance(req.get('path'), str) and bool(req['path'].strip())
    sd_check = submission.get('staging_director_publication_check')
    sd_ok = (
        isinstance(sd_check, dict)
        and sd_check.get('schema') == 'pass1.staging_director_publication_check.v1'
        and sd_check.get('passed') is True
        and sd_check.get('llm_review_token_used') is True
        and sd_check.get('global_hand_plan') == 'staging_director'
    )
    if not (status_ok and req_ok and sd_ok):
        reason = submission.get('reason') or submission.get('status') or 'staging_director_did_not_publish'
        raise RuntimeError(
            f"staging_director failed (status={submission.get('status')!r}, "
            f"sd_check_ok={sd_ok}): {reason}"
        )
    return submission


def compute_pass1_cache_isolation_digest(
    *,
    global_hand_plan: str,
    retarget_mode: str | None,
    stage3_mode: str | None,
    input_digests: dict,
    code_version: str,
) -> str:
    payload = dict(
        global_hand_plan=str(global_hand_plan),
        retarget_mode=str(retarget_mode) if retarget_mode is not None else None,
        stage3_mode=str(stage3_mode) if stage3_mode is not None else None,
        input_digests=dict(input_digests or {}),
        code_version=str(code_version),
    )
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


_AUTO_GEOMETRY_REMOTE_SCRIPT = r"""
import importlib.util, json, sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
release_root = Path(payload['release_root']).resolve(strict=True)
remote_mod_path = release_root / 'pi' / 'pass1_remote.py'
spec = importlib.util.spec_from_file_location('pass1_remote_vp_auto_geo', remote_mod_path)
remote_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote_mod)

res = remote_mod.publish_auto_geometry_from_frozen_state(
    release_root=release_root,
    target=payload['target'],
    frozen_state_path=payload['frozen_state_path'],
    output_dir=payload['output_dir'],
    model_cache_dir=payload.get('model_cache_dir'),
    retarget_mode=payload.get('retarget_mode') or 'contact_28dof',
    stage3_mode=payload.get('stage3_mode') or 'geometric_init_v1',
    skip_final_publish=False,
    t0_unaided_horizon_s=payload.get('t0_unaided_horizon_s'),
    skip_t0_unaided_check=bool(payload.get('skip_t0_unaided_check', False)),
    t0_cache_dir=payload.get('t0_cache_dir'),
)
print(json.dumps(res, ensure_ascii=False, allow_nan=False))
"""


_STAGING_DIRECTOR_SEED_REMOTE_SCRIPT = r"""
import importlib.util, json, sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
release_root = Path(payload['release_root']).resolve(strict=True)
remote_mod_path = release_root / 'pi' / 'pass1_remote.py'
spec = importlib.util.spec_from_file_location('pass1_remote_vp_staging_dir', remote_mod_path)
remote_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote_mod)

res = remote_mod.prepare_staging_director_seed(
    release_root=release_root,
    target=payload['target'],
    frozen_state_path=payload['frozen_state_path'],
    output_dir=payload['output_dir'],
    model_cache_dir=payload.get('model_cache_dir'),
    retarget_mode=payload.get('retarget_mode') or 'contact_28dof',
    stage3_mode=payload.get('stage3_mode') or 'geometric_init_v1',
    t0_unaided_horizon_s=payload.get('t0_unaided_horizon_s'),
    skip_t0_unaided_check=bool(payload.get('skip_t0_unaided_check', False)),
    t0_cache_dir=payload.get('t0_cache_dir'),
    pre_post_offset_s=float(payload.get('pre_post_offset_s', 0.12)),
)
print(json.dumps(res, ensure_ascii=False, allow_nan=False))
"""


_EXTRACT_STAGE12_FROZEN_SCRIPT = r"""
import json, os, sys, tempfile
from pathlib import Path

payload = json.loads(sys.stdin.read())
ws = Path(payload['stage12_workspace']).resolve(strict=True)
session = payload['session']
out_path = Path(payload['remote_frozen_state_path'])
folder = ws / 'authoring' / session
stage_state = json.loads((folder / 'STAGE_STATE.json').read_text(encoding='utf-8'))
frozen_ref = stage_state.get('frozen_object_state_ref')
if not frozen_ref:
    raise ValueError(f'Missing frozen_object_state_ref in {folder / "STAGE_STATE.json"}')
state_doc = json.loads((folder / 'states' / f'{frozen_ref}.json').read_text(encoding='utf-8'))
reviewed = set()
for receipt in folder.glob('inspect.*/result/RESULT.json'):
    insp = json.loads(receipt.read_text(encoding='utf-8'))
    for row in insp.get('frames', ()):
        if isinstance(row.get('frame'), int):
            reviewed.add(int(row['frame']))
for fid in (stage_state.get('seeded_reviewed_frames') or ()):
    if isinstance(fid, int):
        reviewed.add(int(fid))
if reviewed:
    state_doc['reviewed_frames'] = sorted(reviewed)
if stage_state.get('scene_annotations'):
    state_doc['scene_annotations'] = stage_state['scene_annotations']
tc_path = folder / 'TASK_CRITERIA.json'
if tc_path.is_file():
    state_doc['task_criteria'] = json.loads(tc_path.read_text(encoding='utf-8'))
obj_ev_path = folder / 'OBJECT_INTERACTION_EVIDENCE.json'
if obj_ev_path.is_file():
    state_doc['object_interaction_evidence'] = json.loads(obj_ev_path.read_text(encoding='utf-8'))
elif isinstance(stage_state.get('object_interaction_evidence'), dict):
    state_doc['object_interaction_evidence'] = stage_state['object_interaction_evidence']
state_doc['base_state_frozen_object_ref'] = frozen_ref
out_path.parent.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile('w', dir=out_path.parent, delete=False, encoding='utf-8') as f:
    json.dump(state_doc, f, indent=2, ensure_ascii=False, allow_nan=False)
    f.write('\n')
    tmp = f.name
os.replace(tmp, out_path)
print(json.dumps({'frozen_object_state_path': str(out_path), 'frozen_object_state_ref': frozen_ref}))
"""


def read(path):
    return json.loads(Path(path).read_text())


def usage(path):
    counts={}
    turns=0
    if path.is_file():
        recorded=path.read_text()
        complete=recorded if recorded.endswith('\n') else recorded.rpartition('\n')[0]
        for line in complete.splitlines():
            row=json.loads(line)
            turns+=1
            for key,value in row.get('usage',{}).items():
                if type(value) is int:
                    counts[key]=counts.get(key,0)+value
    return dict(turns=turns,totals=counts,path=str(path))


def aggregate_pass2_usage(pass2_root: Path) -> dict:
    pass2_root = Path(pass2_root)
    paths = [pass2_root / 'usage.jsonl']
    controllers_dir = pass2_root / 'controllers'
    if controllers_dir.is_dir():
        for child in sorted(controllers_dir.iterdir()):
            if child.is_dir():
                paths.append(child / 'usage.jsonl')
    turns = 0
    totals = {}
    sessions = []
    for path in paths:
        part = usage(path)
        turns += part['turns']
        for key, value in part['totals'].items():
            totals[key] = totals.get(key, 0) + value
        if part['turns'] > 0 or path.is_file():
            sessions.append(part)
    return dict(
        turns=turns,
        totals=totals,
        path=str(pass2_root / 'usage.jsonl'),
        session_count=len(sessions),
        sessions=sessions,
    )


_PASS2_REPLY_CHANNEL = """
import json, os, sys
# Native extensions can write directly to fd 1. Reserve a separate descriptor
# for the single JSON reply before loading any simulation code.
_reply_stream = os.fdopen(os.dup(1), 'w', encoding='utf-8')
os.dup2(2, 1)

def reply(value):
    print(json.dumps(value, allow_nan=False), file=_reply_stream, flush=True)
"""

_PASS2_SERVICE_SCRIPT = _PASS2_REPLY_CHANNEL + """
from pathlib import Path
from trajectory_harness.pi_tools.service import DomainTools
from trajectory_harness.repair.service import RepairService
from trajectory_harness.repair.stage3_execution import head_info, export_end

def open_run(root):
    tools = DomainTools(Path(root) / 'DOMAIN.json')
    if tools.root != Path(root).resolve():
        raise ValueError('DOMAIN.json points to a different run')
    return RepairService(tools)
"""

_PASS2_HEAD_REMOTE_SCRIPT = _PASS2_SERVICE_SCRIPT + """
reply(head_info(open_run(sys.argv[1])))
"""

_INDEPENDENT_PREFIX_REPLAY_REMOTE_SCRIPT = _PASS2_SERVICE_SCRIPT + """
from trajectory_harness.repair.stage3_execution import independent_prefix_replay
payload = json.load(sys.stdin)
service = open_run(payload['remote_run'])
reply(independent_prefix_replay(
    service,
    payload['output_dir'],
    target_stop_reference_s=payload.get('target_stop_reference_s'),
))
"""


DEFAULT_PASS2_RELAY_MAX_TURNS = None
DEFAULT_PASS2_RELAY_CONTEXT_TOKENS = None
DEFAULT_MAX_NO_PROGRESS_RELAYS_PER_HEAD_REV = 2
_PASS2_RELAY_TURNS_DISABLED_TOKENS = frozenset({'0', 'none', 'null', 'off', 'disabled'})


def parse_pass2_relay_max_turns(value):
    """Parse --pass2-relay-max-turns: positive int (e.g. 75, 120, 150), or 0/'none'/'off'/'disabled' to disable turn cut."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError('--pass2-relay-max-turns must be a non-negative integer or "none"')
    if isinstance(value, int):
        if value < 0:
            raise ValueError('--pass2-relay-max-turns must be a non-negative integer or "none"')
        return value
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in _PASS2_RELAY_TURNS_DISABLED_TOKENS:
            return 0
        try:
            parsed = int(raw, 10)
        except ValueError as exc:
            raise ValueError(f'--pass2-relay-max-turns must be a non-negative integer or "none" (got {value!r})') from exc
        if parsed < 0:
            raise ValueError('--pass2-relay-max-turns must be a non-negative integer or "none"')
        return parsed
    raise ValueError('--pass2-relay-max-turns must be a non-negative integer or "none"')


def _argparse_pass2_relay_max_turns(value):
    try:
        return parse_pass2_relay_max_turns(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def resolve_pass2_relay_policy(
    *,
    relay_horizon_s=None,
    relay_max_turns=None,
    relay_context_tokens=None,
):
    """Resolve optional active safe-point relay thresholds for Pass 2.

    Context-token and turn-count relay cutoffs are disabled by default (relying on
    pi/context.mjs native KV-preserving epoch archive and high/low batch image pruning
    for short clips). Passing `--pass2-relay-horizon-s` enables horizon-based relay
    alone without silently injecting a 150k context cutoff or 75-turn cutoff unless
    explicitly requested via `--pass2-relay-context-tokens` / `--pass2-relay-max-turns`.
    When no relay flag is set, returns None (preserving single-session behavior).
    """
    horizon = None
    if relay_horizon_s is not None:
        horizon = float(relay_horizon_s)
        if not math.isfinite(horizon) or horizon <= 0:
            raise ValueError('--pass2-relay-horizon-s must be a positive finite number')
    parsed_turns = parse_pass2_relay_max_turns(relay_max_turns)
    if relay_context_tokens is not None:
        if isinstance(relay_context_tokens, bool) or not isinstance(relay_context_tokens, int) or relay_context_tokens < 0:
            raise ValueError('--pass2-relay-context-tokens must be a non-negative integer')
    if horizon is not None:
        eff_turns = DEFAULT_PASS2_RELAY_MAX_TURNS if parsed_turns is None else (parsed_turns if parsed_turns > 0 else None)
        eff_tokens = DEFAULT_PASS2_RELAY_CONTEXT_TOKENS if relay_context_tokens is None else (relay_context_tokens if relay_context_tokens > 0 else None)
        return {
            'relay_horizon_s': horizon,
            'relay_max_turns': eff_turns,
            'relay_context_tokens': eff_tokens,
        }
    eff_turns = parsed_turns if (parsed_turns is not None and parsed_turns > 0) else None
    eff_tokens = relay_context_tokens if (relay_context_tokens is not None and relay_context_tokens > 0) else None
    if eff_turns is None and eff_tokens is None:
        return None
    return {
        'relay_horizon_s': None,
        'relay_max_turns': eff_turns,
        'relay_context_tokens': eff_tokens,
    }


def _relay_policy_cli_args(
    relay_policy,
    *,
    for_new_controller: bool = False,
    explicit_disable_max_turns: bool = False,
    stop_after_reference_s: float | None = None,
) -> list[str]:
    out: list[str] = []
    if isinstance(relay_policy, dict):
        if relay_policy.get('relay_horizon_s') is not None:
            h_str = str(relay_policy['relay_horizon_s'])
            out.extend(['--relay-horizon-s', h_str])
            if for_new_controller:
                out.extend(['--session-horizon-hint-s', h_str])
        if relay_policy.get('relay_max_turns') is not None:
            out.extend(['--relay-max-turns', str(relay_policy['relay_max_turns'])])
        elif explicit_disable_max_turns or (
            for_new_controller
            and 'relay_max_turns' in relay_policy
            and relay_policy['relay_max_turns'] is None
        ):
            out.extend(['--relay-max-turns', '0'])
        if relay_policy.get('relay_context_tokens') is not None:
            out.extend(['--relay-context-tokens', str(relay_policy['relay_context_tokens'])])
    elif explicit_disable_max_turns and for_new_controller:
        out.extend(['--relay-max-turns', '0'])
    if stop_after_reference_s is not None:
        out.extend(['--stop-after-reference-s', str(float(stop_after_reference_s))])
    return out


def head_reached_stop_target(head_info, stop_after_reference_s) -> bool:
    """True iff no pending_execution and qualified committed prefix reaches stop_after_reference_s."""
    if stop_after_reference_s is None or not isinstance(head_info, dict):
        return False
    if head_info.get('pending_execution'):
        return False
    target = float(stop_after_reference_s)
    if not math.isfinite(target) or target <= 0:
        return False
    qual = head_info.get('qualified_committed_reference_time_s')
    if isinstance(qual, (int, float)) and not isinstance(qual, bool) and math.isfinite(float(qual)):
        return float(qual) >= target - 1e-9
    ref = head_info.get('reference_time_s')
    if isinstance(ref, (int, float)) and not isinstance(ref, bool) and math.isfinite(float(ref)):
        return float(ref) >= target - 1e-9
    return False


def decide_pass2_relay(
    *,
    controller_status,
    head_info,
    budget_stop_path,
    relay_count,
    max_relays,
    last_relay_head_rev,
    last_relay_ref_s=None,
    relay_horizon_s=None,
    relay_max_turns=None,
    relay_context_tokens=None,
    stop_after_reference_s=None,
    session_handoff=None,
    consecutive_no_progress_relays=0,
    max_no_progress_relays_per_head_rev=DEFAULT_MAX_NO_PROGRESS_RELAYS_PER_HEAD_REV,
    stage3_refinement_installed=False,
):
    """Decide whether to spawn a fresh Pass 2 relay controller without risking infinite loops or budget-stop bypass."""
    if budget_stop_path is not None:
        return False, None, f'durable budget stop recorded at {budget_stop_path}'
    head_info = head_info if isinstance(head_info, dict) else {}
    if head_info.get('budget_stopped'):
        return False, None, 'remote budget account is already stopped'
    if head_reached_stop_target(head_info, stop_after_reference_s):
        qual_s = head_info.get('qualified_committed_reference_time_s', head_info.get('reference_time_s'))
        return (
            False,
            None,
            f'stop_after_reference_s reached ({float(qual_s):.6f} >= {float(stop_after_reference_s):.6f})',
        )
    status_str = controller_status.get('status') if isinstance(controller_status, dict) else controller_status
    ctrl_relay_requested = bool(controller_status.get('relay_requested')) if isinstance(controller_status, dict) else False
    handoff = session_handoff if isinstance(session_handoff, dict) else {}
    relay_requested = bool(handoff.get('relay_requested')) or ctrl_relay_requested
    handoff_reason = handoff.get('relay_reason') or (
        controller_status.get('relay_reason') if isinstance(controller_status, dict) else None
    )
    handoff_trigger = handoff.get('trigger_kind') or (
        controller_status.get('trigger_kind') if isinstance(controller_status, dict) else None
    )
    handoff_turns = int(handoff.get('session_turns') or 0)
    reason_text = str(handoff_reason or '')
    is_turn_or_context_relay = relay_requested and (
        handoff_trigger in ('relay_max_turns', 'relay_context_tokens')
        or reason_text.startswith('relay_max_turns')
        or reason_text.startswith('relay_context_tokens')
    )
    head_rev = int(head_info.get('revision') or 0)
    pending_exec = head_info.get('pending_execution')
    reached_task_end = bool(head_info.get('reached_task_end'))
    policy_configured = (
        relay_horizon_s is not None
        or relay_max_turns is not None
        or relay_context_tokens is not None
    )
    eligible = (
        relay_requested
        or policy_configured
        or bool(pending_exec)
        or stage3_refinement_installed
        or (status_str == 'returned' and head_rev > 0)
    )
    if not eligible:
        return (
            False,
            None,
            f'controller_status={status_str!r} head_rev={head_rev} pending_execution={pending_exec!r} (relay not triggered)',
        )
    if relay_count >= max_relays:
        return False, None, f'max pass2 relays reached ({relay_count}/{max_relays}) at head_rev={head_rev}'
    cur_ref_s = head_info.get('reference_time_s')
    head_regressed = (
        last_relay_ref_s is not None
        and isinstance(cur_ref_s, (int, float))
        and not isinstance(cur_ref_s, bool)
        and float(cur_ref_s) < float(last_relay_ref_s) - 1e-9
    )
    head_advanced = (
        last_relay_head_rev is None
        or (head_rev > last_relay_head_rev and not head_regressed)
    )
    if not (pending_exec is not None or head_advanced):
        if (
            (status_str == 'returned' and is_turn_or_context_relay and handoff_turns > 0)
            or bool(stage3_refinement_installed)
            or head_regressed
        ):
            if consecutive_no_progress_relays >= max_no_progress_relays_per_head_rev:
                return (
                    False,
                    None,
                    (
                        f'consecutive no-progress relay cap reached '
                        f'({consecutive_no_progress_relays}/{max_no_progress_relays_per_head_rev}) '
                        f'at head_rev={head_rev} (head_regressed={head_regressed})'
                    ),
                )
        else:
            return (
                False,
                None,
                f'head revision did not advance (head_rev={head_rev}, last_relay_head_rev={last_relay_head_rev}, pending_execution=None)',
            )
    if pending_exec:
        reason = f'reconcile_pending_execution:{pending_exec}'
    elif reached_task_end:
        reason = 'finish_at_task_end'
    elif relay_requested and handoff_reason:
        rev_tag = f'_rev_{head_rev}'
        reason = reason_text if rev_tag in reason_text else f'{reason_text}{rev_tag}'
    elif relay_horizon_s is not None:
        reason = f'horizon_checkpoint_relay_rev_{head_rev}'
    else:
        reason = f'checkpoint_relay_rev_{head_rev}'
    return True, reason, f'relaying ({reason}) from head_rev={head_rev}'


def _session_horizon_advisory_line(horizon_s: float) -> str:
    return (
        f'Session horizon hint: aim for roughly ~{float(horizon_s):.1f} s of clean committed progress '
        'in this session (keep your local workbench window sizing adaptive to the motion), then stop cleanly '
        'after calling commit on a healthy checkpoint (or call finish if task_end is reached) so the '
        'orchestrator can relay to a fresh session.'
    )


DEFAULT_STAGE3_WINDOW_S = 8.0
DEFAULT_STAGE3_LOOKAHEAD_BUFFER_S = 1.5


def compute_stage3_window_spec(
    source_frames,
    source_times_s,
    *,
    start_time_s: float,
    window_s: float,
    lookahead_buffer_s: float,
    window_index: int = 0,
) -> dict:
    """Compute a valid `--stage3-window` JSON spec from clip clock + public configurable window parameters."""
    frames = [int(f) for f in source_frames]
    times = [float(t) for t in source_times_s]
    if len(frames) < 2 or len(frames) != len(times):
        raise ValueError('compute_stage3_window_spec requires >=2 matching source_frames and source_times_s')
    if not (math.isfinite(window_s) and window_s > 0.0):
        raise ValueError('stage3_window_s must be positive and finite')
    if not (math.isfinite(lookahead_buffer_s) and 0.0 <= lookahead_buffer_s < window_s):
        raise ValueError('stage3_lookahead_buffer_s must satisfy 0 <= buffer < stage3_window_s')

    t_start = max(times[0], min(float(start_time_s), times[-1]))
    # Pick the latest source frame at or before t_start so the window always covers the active END.
    start_idx = 0
    for i, t in enumerate(times):
        if t <= t_start + 1e-9:
            start_idx = i
        else:
            break
    if start_idx >= len(frames) - 1:
        start_idx = len(frames) - 2

    target_end_t = min(times[-1], times[start_idx] + float(window_s))
    end_idx = start_idx + 1
    for i in range(start_idx + 1, len(frames)):
        end_idx = i
        if times[i] >= target_end_t - 1e-6:
            break

    core_span = max(0.0, float(window_s) - float(lookahead_buffer_s))
    target_core_end_t = min(times[end_idx], times[start_idx] + core_span) if end_idx < len(frames) - 1 else times[end_idx]
    core_end_idx = start_idx
    for i in range(start_idx, end_idx + 1):
        if times[i] <= target_core_end_t + 1e-6:
            core_end_idx = i
        else:
            break
    core_end_idx = max(start_idx, min(end_idx, core_end_idx))

    return dict(
        window_index=int(window_index),
        start_frame=int(frames[start_idx]),
        end_frame=int(frames[end_idx]),
        core_start_frame=int(frames[start_idx]),
        core_end_frame=int(frames[core_end_idx]),
        overlap_with_prev_frames=None,
        overlap_with_next_frames=None,
        window_mode='alternating_lookahead',
        entry_hand_load={},
        exit_hand_load={},
        window_s=[round(times[start_idx], 6), round(times[end_idx], 6)],
        core_window_s=[round(times[start_idx], 6), round(times[core_end_idx], 6)],
    )


_ADVANCE_REMOTE_SCRIPT = _PASS2_SERVICE_SCRIPT + """
from trajectory_harness.repair.stage3_fast_forward import advance
payload = json.load(sys.stdin)
service = open_run(payload.pop('remote_run'))
import tempfile
with tempfile.NamedTemporaryFile(dir=service.tools.root, prefix='advance_', suffix='.log', delete=False) as log:
    os.dup2(log.fileno(), 1)
    result = advance(service, **payload)
    reply(dict(result, diagnostics_path=log.name))
"""

_FINISH_REMOTE_SCRIPT = _PASS2_SERVICE_SCRIPT + """
service = open_run(sys.argv[1])
head = head_info(service)
if not head['reached_task_end'] or head['pending_execution'] or head['revision'] != int(sys.argv[2]):
    raise RuntimeError('Finish requires the exact terminal head')
response = service.tools.call('finish', {}, 'stage3-finish-' + str(head['revision']))
if response.get('isError'):
    raise RuntimeError(response['content'][0]['text'])
reply(dict(delivery_artifact_id=json.loads(response['content'][0]['text'])['delivery_artifact_id']))
"""


def alternating_focus(decision, stop_s=None):
    trial = decision.get('trial') or {}
    failure = trial.get('failure') or {}
    return dict(origin=decision['head'], coverage_reference_s=decision.get('coverage_reference_s'),
                observation=decision['reason'], failure=failure or None, auto_committed=decision.get('auto_committed'),
                selection={k: trial[k] for k in ('reason', 'verified_through_s', 'continuation_horizon_s',
                           'minimum_advance_s', 'observed_onset_s', 'pre_onset_lead_s', 'excluded_counts') if k in trial},
                batch_ref=trial.get('batch_ref'), candidate_id=trial.get('candidate_id'),
                stop_reference_s=stop_s, breakpoint_reference_s=failure.get('reference_time_s'))


_READ_CLIP_CLOCK_REMOTE_SCRIPT = """
import json, sys, tempfile
from pathlib import Path
import numpy as np

run_dir = Path(sys.argv[1]).resolve(strict=True)
out_frozen_path = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 and sys.argv[2] else None
req_doc = json.loads((run_dir / "TRAJECTORY_REQUEST.json").read_text(encoding="utf-8"))
bundle_path = Path(req_doc["bundle"]["path"]).resolve(strict=True)
bundle_doc = json.loads(bundle_path.read_text(encoding="utf-8"))
clip_json = Path(bundle_doc["artifacts"]["clip"]["path"]).resolve(strict=True)
traj_npz = clip_json.with_name("trajectory.npz")
with np.load(traj_npz, allow_pickle=False) as zf:
    frames = [int(f) for f in np.asarray(zf["source_frame"], dtype=np.int64).tolist()]
    ts = np.asarray(zf["timestamps"], dtype=np.float64)
    times = [float(t - ts[0]) for t in ts.tolist()]
front_path = None
plan_path = run_dir / "PLAN.json"
if plan_path.is_file():
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    front_path = ((plan_doc.get("inputs") or {}).get("frontend_manifest") or {}).get("path")
if not front_path:
    front_path = ((bundle_doc.get("sources") or {}).get("frontend_manifest") or {}).get("path")

frozen_state_path = None
if out_frozen_path is not None and isinstance(req_doc.get("authoring_state"), dict):
    # Preserve rich frozen_object_state.json (with scene_annotations / object_interaction_evidence) if already saved nearby.
    existing_frozen = next(
        (p for p in (run_dir / "frozen_object_state.json", run_dir.parent / "frozen_object_state.json") if p.is_file()),
        None,
    )
    if existing_frozen is not None:
        frozen_state_path = str(existing_frozen.resolve())
    else:
        auth_path = Path(req_doc["authoring_state"]["path"]).resolve(strict=True)
        auth_doc = json.loads(auth_path.read_text(encoding="utf-8"))
        spec = dict(auth_doc.get("spec") or {})
        spec["hand_edits"] = {}
        clean_doc = dict(scope=auth_doc.get("scope") or {}, spec=spec)
        for extra_k in ("scene_annotations", "object_interaction_evidence"):
            if auth_doc.get(extra_k) is not None:
                clean_doc[extra_k] = auth_doc[extra_k]
        if isinstance(req_doc.get("video_semantic_spec"), dict):
            vss_path = Path(req_doc["video_semantic_spec"]["path"]).resolve(strict=True)
            vss_doc = json.loads(vss_path.read_text(encoding="utf-8"))
            if isinstance(vss_doc.get("reviewed_frames"), list):
                clean_doc["reviewed_frames"] = vss_doc["reviewed_frames"]
        if isinstance(req_doc.get("task_criteria"), dict):
            tc_path = Path(req_doc["task_criteria"]["path"]).resolve(strict=True)
            clean_doc["task_criteria"] = json.loads(tc_path.read_text(encoding="utf-8"))
        out_frozen_path.parent.mkdir(parents=True, exist_ok=True)
        out_frozen_path.write_text(json.dumps(clean_doc, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
        frozen_state_path = str(out_frozen_path)

print(json.dumps({
    "source_frames": frames,
    "time_s": times,
    "frontend_manifest_path": front_path,
    "frozen_object_state_path": frozen_state_path,
    "compiled_model_sha256": bundle_doc.get("compiled_model_sha256"),
    "stage3_mode": req_doc.get("stage3_mode"),
    "retarget_mode": req_doc.get("retarget_mode"),
    "hands": bundle_doc.get("hands") or [],
    "objects": bundle_doc.get("objects") or [],
}, ensure_ascii=False, allow_nan=False))
"""


_READ_ACTIVE_STAGE3_REMOTE_SCRIPT = """
import json, sys
from pathlib import Path

remote_run = Path(sys.argv[1]).resolve(strict=True)
meta_path = remote_run / "repair" / "stage3_local" / "ACTIVE_STAGE3_LOCAL.json"
if not meta_path.is_file():
    print(json.dumps({"present": False}, ensure_ascii=False))
else:
    print(json.dumps({"present": True, "meta": json.loads(meta_path.read_text(encoding="utf-8"))}, ensure_ascii=False))
"""


_EXPORT_PASS2_REAL_END_REMOTE_SCRIPT = _PASS2_SERVICE_SCRIPT + """
payload = json.load(sys.stdin)
reply(export_end(open_run(payload['remote_run']), payload['out_json']))
"""


_REVALIDATE_INITIAL_DRAFT = _PASS2_REPLY_CHANNEL + """
import secrets
from pathlib import Path
payload = json.load(sys.stdin)
config = payload['config']
sys.path.insert(0, str(Path(config['release'])/'pi'))
from pass1_remote import revalidate_initial_draft
config.update(mode='authoring', session=secrets.token_hex(32), runtime=sys.executable)
reply(revalidate_initial_draft(config, *payload['source']))
"""


_INSTALL_STAGE3_LOCAL_REMOTE_SCRIPT = """
import json, sys
from pathlib import Path
from trajectory_harness.repair.stage3_local import install_stage3_local_draft

payload = json.loads(sys.stdin.read())
res = install_stage3_local_draft(
    payload["remote_run"],
    payload["window_draft_path"],
    window_index=payload.get("window_index"),
    real_end_state_sha256=payload.get("real_end_state_sha256"),
    real_end_reference_time_s=payload.get("real_end_reference_time_s"),
    real_end_actual_time_s=payload.get("real_end_actual_time_s"),
)
print(json.dumps(res, ensure_ascii=False, allow_nan=False))
"""


def pass1_run_argv(joint_python, release, video, hints, output, *, known_meshes=None):
    argv=[str(joint_python),'-B',str(Path(release)/'pipeline/run.py'),'--video',str(video),
          '--deployment',str(Path(release)/'DEPLOYMENT.json'),'--hints',str(hints),
          '--output',str(output),'--agent-trajectory']
    if known_meshes is not None:
        argv.extend(['--known-meshes',str(known_meshes)])
    return argv


_PASS1_FEEDBACK_REMOTE_SCRIPT = """
import json, sys
from pathlib import Path
from library.pass1_skill_feedback import (
    record_pass2_outcome_to_pass1_skills,
    summarize_pass2_outcome,
)

payload = json.loads(sys.stdin.read())
remote_run = Path(payload["remote_run"])
repair_state = {}
task_id = payload.get("task_id")
source_sha = payload.get("source_video_sha256")

for state_dir in (remote_run / "state", remote_run / "store/state"):
    if not state_dir.is_dir():
        continue
    try:
        from trajectory_harness import Harness
        h = Harness(state_dir)
        listed = h.list_tasks()
        tasks = listed.get("tasks") or []
        tid = task_id or (tasks[-1].get("task_id") if tasks else None)
        if tid:
            h_state = h.read_task_snapshot(tid, include_artifacts=True)
            if isinstance(h_state, dict):
                repair_state["repair_rewinds"] = h_state.get("repair_rewinds") or {}
                task_obj = h_state.get("task") or {}
                if not task_id and isinstance(task_obj.get("task_id"), str):
                    task_id = task_obj["task_id"]
                src_aid = task_obj.get("source_artifact_id")
                if not source_sha and src_aid:
                    art = (h_state.get("artifacts") or {}).get(src_aid) or {}
                    if isinstance(art.get("sha256"), str) and art["sha256"].strip():
                        source_sha = art["sha256"].strip()
                break
    except Exception:
        pass

if not source_sha:
    for cand in (remote_run / "input/source.json", remote_run / "store/input/source.json"):
        if cand.is_file():
            try:
                sdoc = json.loads(cand.read_text())
                sv = sdoc.get("source_video")
                if isinstance(sv, dict) and isinstance(sv.get("sha256"), str) and sv["sha256"].strip():
                    source_sha = sv["sha256"].strip()
                    break
            except Exception:
                pass

task_id = task_id or remote_run.name or "unknown_task"
run_id = payload.get("run_id") or remote_run.name or "unknown_run"
if not source_sha:
    raise ValueError("Unable to resolve source_video_sha256 for Pass 1 skill feedback")

pass2_outcome = summarize_pass2_outcome(
    payload.get("final") or [],
    payload.get("deliveries") or [],
    repair_state=repair_state,
)
result = record_pass2_outcome_to_pass1_skills(
    payload["pass1_provenance"],
    pass2_outcome,
    experience_root=payload["experience_root"],
    source_video_sha256=source_sha,
    task_id=task_id,
    run_id=run_id,
    skill_subdir=payload.get("skill_subdir") or "pass1_skills",
)
print(json.dumps(result, ensure_ascii=False, allow_nan=False))
"""


def record_pass1_skill_feedback_best_effort(
    *,
    author_dir,
    local,
    final,
    deliveries,
    remote_run,
    compute,
    remote_python,
    stage,
    ready=None,
):
    """Best-effort, strictly non-fatal cross-stage feedback from Pass 2 completion to Pass 1 skills."""
    try:
        sub_path = Path(author_dir) / 'SUBMISSION.json'
        if not sub_path.is_file():
            return None
        submission = read(sub_path)
        if not isinstance(submission, dict):
            return None
        prov = submission.get('pass1_provenance')
        if not isinstance(prov, dict):
            res_block = submission.get('result')
            if isinstance(res_block, dict):
                prov = res_block.get('pass1_provenance')
        if not isinstance(prov, dict) or not (prov.get('skill_refs') or []):
            return None
        exp_root = (
            prov.get('experience_root')
            or ((ready or {}).get('compute') or {}).get('experience_root')
            or (compute or {}).get('experience_root')
            or str(Path(remote_run).parent / 'experience')
        )
        skill_subdir = prov.get('skill_library_subdir') or 'pass1_skills'
        source_sha = (
            prov.get('source_video_sha256')
            or submission.get('source_video_sha256')
            or (submission.get('source_video') or {}).get('sha256')
            or ((submission.get('result') or {}).get('source_video') or {}).get('sha256')
        )
        payload_obj = {
            'pass1_provenance': prov,
            'final': final,
            'deliveries': deliveries,
            'remote_run': str(remote_run),
            'experience_root': str(exp_root),
            'skill_subdir': str(skill_subdir),
            'source_video_sha256': source_sha,
            'run_id': Path(local).name,
        }
        payload_bytes = json.dumps(payload_obj, ensure_ascii=False, allow_nan=False).encode('utf-8')
        feedback = remote_python(_PASS1_FEEDBACK_REMOTE_SCRIPT, payload=payload_bytes, timeout=120)
        out_path = Path(local) / 'PASS1_SKILL_FEEDBACK.json'
        out_path.write_text(json.dumps(feedback, indent=2, ensure_ascii=False) + '\n')
        stage('pass1_skill_feedback', {
            'status': feedback.get('status') if isinstance(feedback, dict) else None,
            'recorded_count': feedback.get('recorded_count', 0) if isinstance(feedback, dict) else 0,
            'skipped_overwritten_count': (
                feedback.get('skipped_overwritten_count', 0) if isinstance(feedback, dict) else 0
            ),
            'path': str(out_path),
        })
        return feedback
    except Exception as exc:
        try:
            stage('pass1_skill_feedback_warning', {'error': str(exc)})
        except Exception:
            pass
        return None


def pipeline_event(name, value):
    row = dict(value)
    if 'phase' in row:
        row['target_phase'] = row.pop('phase')
    row.update(time=time.time(), phase=name)
    return row


def resume_release(pass2, release):
    """Validate the pinned release before advancing, installing a draft or launching a relay."""
    for name in ('COMPUTE.json', 'SESSION.json'):
        path = pass2 / name
        if not path.is_file() and name == 'SESSION.json':
            continue  # A prepared run may not have started its first controller.
        pinned = read(path)['release']
        for field in ('release_id', 'remote_root', 'catalog_digest', 'protocol_digest'):
            if not pinned.get(field) or pinned[field] != release.get(field):
                raise ValueError(f'Cannot resume: {name} differs in {field}. '
                                 f'Use the frozen controller bundle for {pinned.get("release_id")}.')
    return Path(release['remote_root'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    target=parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--video',help='Local video path or an absolute path on the configured compute host')
    target.add_argument('--author-run',help='Existing remote Pass-1 run to finish after it pauses')
    target.add_argument('--refit-from',help='Remote Pass-1 PLAN.json supplying verified same-video perceptual components')
    target.add_argument('--cached-frontend',help='Verified remote FRONTEND_MANIFEST.json from an existing RGB reconstruction')
    target.add_argument('--published-pass1',help='Remote Pass-1 run with a published trajectory')
    parser.add_argument('--refresh-mesh-anchors',action='store_true',help='Ask Astra to select new same-video SAM3D frames while retaining the bound masks, camera, hand and motion evidence')
    parser.add_argument('--pass1-only',action='store_true',help='Publish and review the new reference before preparing Pass 2')
    parser.add_argument('--pass1-video-out',type=Path,help='Local copy of the published reference comparison, verified against its receipt')
    parser.add_argument('--author-session',type=Path,help='Resume this existing local Astra author session')
    parser.add_argument('--resume-authoring',action='store_true',help='Continue a paused author in the same workflow output')
    parser.add_argument('--resume-pass2',action='store_true',help='Resume an existing Pass-2 run inside --output by spawning a fresh cross-session relay controller')
    parser.add_argument('--known-meshes',type=Path,default=None,help='Optional JSON mapping entity IDs to known .obj mesh paths (skips SAM-3D for overridden entities; default None leaves RGB pipeline unchanged)')
    parser.add_argument('--global-hand-plan',choices=list(VALID_GLOBAL_HAND_PLANS),default=DEFAULT_GLOBAL_HAND_PLAN,help='Pass-1 global Stage 3 hand production plan (default: llm_refined; Plan C: auto_geometry; M1: staging_director)')
    parser.add_argument('--director-max-turns',type=int,default=STAGING_DIRECTOR_DEFAULT_MAX_TURNS,help='Single-session turn limit for --global-hand-plan staging_director (default: 20)')
    parser.add_argument('--key-process-offset-s',type=float,default=DEFAULT_KEY_PROCESS_OFFSET_S,help='Pre/post offset in seconds around each key process frame [t_pre, t_key, t_post] (default: 0.12, aligned with CAUSAL_LOOP_DEFAULTS)')
    parser.add_argument('--stage3-mode',choices=list(VALID_STAGE3_MODES),default=None,help='Optional Pass-1 Stage 3 grounding mode (default: privileged_rehearsal; auto_geometry defaults to geometric_init_v1)')
    parser.add_argument('--retarget-mode',choices=list(VALID_RETARGET_MODES),default=None,help='Optional Pass-1 hand retargeting mode (default: auto; auto_geometry defaults to contact_28dof)')
    parser.add_argument('--t0-unaided-horizon-s',type=float,default=None,help='Optional explicit short-horizon duration (seconds) for Plan C formal t=0 unaided opening check')
    parser.add_argument('--skip-t0-unaided-check',action='store_true',help='Skip Plan C short-horizon formal t=0 unaided opening check (recorded explicitly as status=not_run)')
    parser.add_argument('--initial-window-draft', nargs=2, metavar=('REMOTE_JSON', 'SHA256'),
                        help='Recompile pinned opening hand edits and recheck the same tracks before fresh Native evaluation')
    parser.add_argument('--retarget-cache-seed', nargs=3, metavar=('REMOTE_JSON', 'JSON_SHA256', 'NPZ_SHA256'),
                        help='Seed a fresh workflow with one verified retarget solve. Only identical inputs can hit.')
    parser.add_argument('--base-state',type=str,default=None,help='Optional frozen Stage 2 state JSON path on compute host for controlled Stage 3 A/B runs')
    parser.add_argument('--strategy-handoff',type=str,default=None,help='Optional remote path to out-of-band STRATEGY_HANDOFF.json passed to prepare_from_pass1.py')
    parser.add_argument('--pass2-relay-horizon-s',type=float,default=None,help='Optional per-session committed horizon threshold in seconds (e.g. 18.0) enabling active safe-point cross-session relay on long clips')
    parser.add_argument('--pass2-relay-max-turns',type=_argparse_pass2_relay_max_turns,default=None,help='Optional active safe-point relay threshold on per-session assistant turns (disabled by default; pass a positive int such as 120/150 to enable, or 0/none to disable explicitly)')
    parser.add_argument('--pass2-relay-context-tokens',type=int,default=None,help='Optional active safe-point relay threshold on real/calibrated input context tokens (disabled by default; pass a positive int to enable, or 0 to disable explicitly)')
    parser.add_argument('--max-pass2-relays',type=int,default=8,help='Safety cap on fresh Pass-2 relay sessions (default: 8)')
    parser.add_argument('--alternating-stage3-pass2',action='store_true',help='Enable strict alternating execution: Pass 1 global draft -> Window 0 Stage 3 -> Pass 2 -> Next Window Stage 3 (from real committed END) -> Pass 2 -> ...')
    parser.add_argument('--stage3-window-s',type=float,default=DEFAULT_STAGE3_WINDOW_S,help='Public configurable Stage 3 refinement window span in seconds for alternating mode (default: 8.0; e.g. 5-15s)')
    parser.add_argument('--stage3-lookahead-buffer-s',type=float,default=DEFAULT_STAGE3_LOOKAHEAD_BUFFER_S,help='Stage 3 authoring lookahead within each window, in seconds (default: 1.5). Native evidence determines the committed prefix.')
    parser.add_argument('--alternating-stop-after-s',type=float,default=None,help='Optional reference-time stop cap in seconds for staged alternating validation runs')
    parser.add_argument('--stop-after-reference-s',type=float,default=None,help='Independent clean-stop reference time (s) for continuous Pass 2 once a qualified committed prefix reaches >= T with no pending_execution (triggers independent formal_reset prefix replay)')
    parser.add_argument('--model',type=str,default=None,help='Optional Astra model ID override (defaults to machine.json model.id, keeping thinking=high)')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--project',type=Path,default=HERE)
    parser.add_argument('--poll-seconds',type=int,default=30)
    args=parser.parse_args(argv)
    if args.initial_window_draft and (args.resume_pass2 or not (
            args.published_pass1 and args.alternating_stage3_pass2 and args.base_state)):
        parser.error('--initial-window-draft requires fresh alternating execution with --published-pass1 and --base-state')
    if args.retarget_cache_seed and (args.resume_pass2 or args.resume_authoring or not (
            args.cached_frontend or (args.published_pass1 and args.alternating_stage3_pass2))):
        parser.error('--retarget-cache-seed needs a fresh cached frontend or published alternating run')
    if args.refresh_mesh_anchors and not args.refit_from:
        parser.error('--refresh-mesh-anchors requires --refit-from')
    if args.known_meshes is not None and not args.video:
        parser.error('--known-meshes requires --video')
    if args.pass2_relay_horizon_s is not None and (not math.isfinite(args.pass2_relay_horizon_s) or args.pass2_relay_horizon_s<=0):
        parser.error('--pass2-relay-horizon-s must be a positive finite number')
    if args.pass2_relay_max_turns is not None and args.pass2_relay_max_turns<0:
        parser.error('--pass2-relay-max-turns must be non-negative')
    if args.pass2_relay_context_tokens is not None and args.pass2_relay_context_tokens<0:
        parser.error('--pass2-relay-context-tokens must be non-negative')
    if args.max_pass2_relays<0:
        parser.error('--max-pass2-relays must be non-negative')
    if not math.isfinite(args.stage3_window_s) or args.stage3_window_s<=0:
        parser.error('--stage3-window-s must be a positive finite number')
    if not math.isfinite(args.stage3_lookahead_buffer_s) or args.stage3_lookahead_buffer_s<0 or args.stage3_lookahead_buffer_s>=args.stage3_window_s:
        parser.error('--stage3-lookahead-buffer-s must satisfy 0 <= buffer < --stage3-window-s')
    if args.alternating_stop_after_s is not None and (not math.isfinite(args.alternating_stop_after_s) or args.alternating_stop_after_s<=0):
        parser.error('--alternating-stop-after-s must be a positive finite number')
    if args.stop_after_reference_s is not None and (not math.isfinite(args.stop_after_reference_s) or args.stop_after_reference_s<=0):
        parser.error('--stop-after-reference-s must be a positive finite number')
    if (
        args.stop_after_reference_s is not None
        and args.alternating_stop_after_s is not None
        and abs(float(args.stop_after_reference_s) - float(args.alternating_stop_after_s)) > 1e-9
    ):
        parser.error('--stop-after-reference-s and --alternating-stop-after-s cannot conflict')
    effective_stop_after_s = (
        float(args.stop_after_reference_s)
        if args.stop_after_reference_s is not None
        else (float(args.alternating_stop_after_s) if args.alternating_stop_after_s is not None else None)
    )
    if args.t0_unaided_horizon_s is not None and (not math.isfinite(args.t0_unaided_horizon_s) or args.t0_unaided_horizon_s<=0):
        parser.error('--t0-unaided-horizon-s must be a positive finite number')
    if args.director_max_turns < 1:
        parser.error('--director-max-turns must be a positive integer')
    if not math.isfinite(args.key_process_offset_s) or args.key_process_offset_s < 0:
        parser.error('--key-process-offset-s must be finite and >= 0')
    pass1_prod_cfg=resolve_pass1_production_config(
        global_hand_plan=args.global_hand_plan,
        retarget_mode=args.retarget_mode,
        stage3_mode=args.stage3_mode,
    )
    eff_global_hand_plan=pass1_prod_cfg['global_hand_plan']
    if eff_global_hand_plan == 'staging_director' and args.alternating_stage3_pass2:
        parser.error('--global-hand-plan staging_director is a single global session and cannot be combined with --alternating-stage3-pass2')
    eff_retarget_mode=pass1_prod_cfg['retarget_mode']
    eff_stage3_mode=pass1_prod_cfg['stage3_mode']
    relay_policy=resolve_pass2_relay_policy(
        relay_horizon_s=args.pass2_relay_horizon_s,
        relay_max_turns=args.pass2_relay_max_turns,
        relay_context_tokens=args.pass2_relay_context_tokens,
    )
    explicit_disable_max_turns = (args.pass2_relay_max_turns == 0)
    if args.poll_seconds<=0:
        parser.error('--poll-seconds must be positive')
    if args.author_session and not args.author_run:
        parser.error('--author-session requires --author-run')
    if args.resume_authoring and not args.author_session:
        parser.error('Resume flags require --author-session')
    if args.resume_pass2 and not args.published_pass1:
        parser.error('--resume-pass2 requires --published-pass1')
    if args.resume_pass2 and args.model:
        parser.error('--model cannot be combined with --resume-pass2; resumed Pass-2 relays inherit the frozen controller model')
    for path in (args.refit_from,args.published_pass1,args.cached_frontend):
        if path and not Path(path).is_absolute():parser.error('Remote Pass-1 inputs must be absolute paths')
    project=args.project.resolve()
    sys.path.insert(0,str(project))
    from release_tools import canonical,current,ssh
    from pipeline import find_budget_stop
    release,manifest,profile=current()
    if not (Path(release['manifest']).parent/'DEPLOYED.json').is_file():
        raise ValueError('Install the selected immutable release before running an RGB experiment')
    template=project/'machine.json'
    local=args.output.resolve()
    pass1_code_version=compute_pass1_code_version(project)
    pass1_input_digests=dict(
        video=str(args.video) if args.video else None,
        author_run=str(args.author_run) if args.author_run else None,
        refit_from=str(args.refit_from) if args.refit_from else None,
        cached_frontend=str(args.cached_frontend) if args.cached_frontend else None,
        published_pass1=str(args.published_pass1) if args.published_pass1 else None,
        base_state=str(args.base_state) if args.base_state else None,
        release_id=manifest.get('release_id') if isinstance(manifest, dict) else None,
    )
    pass1_cache_digest=compute_pass1_cache_isolation_digest(
        global_hand_plan=eff_global_hand_plan,
        retarget_mode=eff_retarget_mode,
        stage3_mode=eff_stage3_mode,
        input_digests=pass1_input_digests,
        code_version=pass1_code_version,
    )
    pass1_config_doc=dict(
        schema='pass1_production_config.v1',
        global_hand_plan=eff_global_hand_plan,
        retarget_mode=eff_retarget_mode,
        stage3_mode=eff_stage3_mode,
        code_version=pass1_code_version,
        input_digests=pass1_input_digests,
        cache_isolation_digest=pass1_cache_digest,
        t0_unaided_horizon_s=args.t0_unaided_horizon_s,
        skip_t0_unaided_check=bool(args.skip_t0_unaided_check),
    )
    if args.resume_authoring:
        history=[json.loads(line) for line in (local/'PIPELINE_STATUS.jsonl').read_text().splitlines()]
        if not history or any(row['phase'] not in ('pass1','ssh_wait','pass1_production_config') for row in history):
            raise ValueError('Workflow already left authoring. Inspect its existing run state before continuing.')
        prev_cfg_path=local/PASS1_PRODUCTION_CONFIG_FILENAME
        if prev_cfg_path.is_file():
            prev_cfg=read(prev_cfg_path)
            for ck in ('global_hand_plan','retarget_mode','stage3_mode','code_version'):
                if prev_cfg.get(ck) != pass1_config_doc.get(ck):
                    raise ValueError(
                        f'Cannot --resume-authoring across mismatched Pass-1 production config {ck}: '
                        f'{prev_cfg.get(ck)!r} != {pass1_config_doc.get(ck)!r}'
                    )
    elif args.resume_pass2:
        if not (local/'pass2'/'COMPUTE.json').is_file():
            raise FileNotFoundError(f'--resume-pass2 requires an existing Pass-2 run at {local / "pass2" / "COMPUTE.json"}')
    else:
        local.mkdir(parents=True,exist_ok=False)
    if not args.resume_pass2:
        (local/PASS1_PRODUCTION_CONFIG_FILENAME).write_bytes(canonical(pass1_config_doc)+b'\n')
    if args.model:
        override_cfg=read(template)
        override_cfg.setdefault('model',{})['id']=args.model
        override_path=local/'MACHINE_OVERRIDE.json'
        override_path.write_bytes(canonical(override_cfg)+b'\n')
        template=override_path
    author_dir=args.author_session.resolve(strict=True) if args.author_session else local/'authoring'
    if args.author_session and (author_dir/'SUBMISSION.json').exists():
        raise ValueError('An author session with a completed submission cannot be repinned to another run')
    compute=profile['compute']
    remote=resume_release(local/'pass2', manifest) if args.resume_pass2 else Path(release['remote_root'])
    host=compute['host']
    if not host or host.startswith('-'):
        raise ValueError('Unsafe configured SSH host')
    base_python=compute['python']
    ssh_options=['-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15']
    environment=os.environ.copy()
    proxy=profile.get('network',{}).get('proxy')
    if proxy:
        environment.update(HTTPS_PROXY=proxy,HTTP_PROXY=proxy,ALL_PROXY=proxy,NODE_USE_ENV_PROXY='1')
    remote_env=dict(compute.get('environment',{}))
    remote_env['PYTHONPATH']=':'.join(filter(None,[str(remote/'harness/src'),str(remote/'pipeline'),
        str(remote/'operation_library_v1'),remote_env.get('PYTHONPATH')]))
    remote_env['PYTHONDONTWRITEBYTECODE']='1'
    def remote_python(code,*arguments,payload=None,timeout=120):
        return ssh(profile,['env',*['%s=%s'%pair for pair in remote_env.items()],
                           base_python,'-B','-c',code,*map(str,arguments)],payload,timeout)
    def seed_retarget(workspace):
        if args.retarget_cache_seed:
            target = Path(workspace) / 'shared_base_probe_cache' / 'compiled_models'
            receipt = remote_python(
                "import json,sys; from scene_adapter.contact_retarget_pass1 import seed_retarget_cache; "
                "print(json.dumps(seed_retarget_cache(*sys.argv[1:])))", target, *args.retarget_cache_seed)
            stage('retarget_seed_verified', receipt)

    def cloud(mode,target,workspace,*,refresh_mesh_anchors=False):
        out=author_dir if mode=='authoring' else local/mode
        if mode=='authoring' and eff_global_hand_plan=='auto_geometry':
            out.mkdir(parents=True,exist_ok=True)
            if args.base_state:
                frozen_state_remote=str(args.base_state)
            else:
                s12_out=author_dir if args.author_session else (local/'authoring_stage12')
                s12_ws=Path(workspace)/f'stage12_{pass1_cache_digest[:12]}'
                node_s12=['node',str(HERE/'pi/pass1.mjs'),'--mode','authoring','--machine',str(template),
                    '--output',str(s12_out),'--release',str(remote),'--target',str(target),
                    '--workspace',str(s12_ws),'--stop-after-stage','object_semantic',
                    '--shared-cache-dir',str(Path(workspace)/'shared_base_probe_cache')]
                if args.author_session:
                    node_s12.append('--resume')
                if eff_stage3_mode:
                    node_s12.extend(['--stage3-mode',eff_stage3_mode])
                if eff_retarget_mode:
                    node_s12.extend(['--retarget-mode',eff_retarget_mode])
                subprocess.run([*node_s12,'--check'],check=True,env=environment)
                subprocess.run(node_s12,check=True,env=environment)
                s12_session=(s12_out/'AUTHORING_SESSION').read_text().strip()
                extracted=remote_python(
                    _EXTRACT_STAGE12_FROZEN_SCRIPT,
                    payload=json.dumps(dict(
                        stage12_workspace=str(s12_ws),
                        session=s12_session,
                        remote_frozen_state_path=str(Path(workspace)/f'frozen_object_state_{pass1_cache_digest[:12]}.json'),
                    )).encode('utf-8'),
                    timeout=180,
                )
                frozen_state_remote=extracted['frozen_object_state_path']
            auto_out=Path(workspace)/f'auto_geometry_{pass1_cache_digest[:12]}'
            auto_payload=dict(
                release_root=str(remote),
                target=str(target),
                frozen_state_path=frozen_state_remote,
                output_dir=str(auto_out),
                model_cache_dir=str(Path(workspace)/'shared_base_probe_cache'/'compiled_models'),
                retarget_mode=eff_retarget_mode,
                stage3_mode=eff_stage3_mode,
                t0_unaided_horizon_s=args.t0_unaided_horizon_s,
                skip_t0_unaided_check=bool(args.skip_t0_unaided_check),
                t0_cache_dir=str(Path(workspace)/f'cache_{pass1_cache_digest[:12]}'/'formal_t0'),
            )
            sub=remote_python(_AUTO_GEOMETRY_REMOTE_SCRIPT,payload=json.dumps(auto_payload).encode('utf-8'),timeout=1800)
            validate_auto_geometry_submission(sub)
            (out/'SUBMISSION.json').write_bytes(canonical(sub)+b'\n')
            return sub
        if mode=='authoring' and eff_global_hand_plan=='staging_director':
            out.mkdir(parents=True,exist_ok=True)
            if args.base_state:
                frozen_state_remote=str(args.base_state)
            else:
                s12_out=local/'authoring_stage12'
                s12_ws=Path(workspace)/f'stage12_{pass1_cache_digest[:12]}'
                node_s12=['node',str(HERE/'pi/pass1.mjs'),'--mode','authoring','--machine',str(template),
                    '--output',str(s12_out),'--release',str(remote),'--target',str(target),
                    '--workspace',str(s12_ws),'--stop-after-stage','object_semantic',
                    '--shared-cache-dir',str(Path(workspace)/'shared_base_probe_cache')]
                if eff_stage3_mode:
                    node_s12.extend(['--stage3-mode',eff_stage3_mode])
                if eff_retarget_mode:
                    node_s12.extend(['--retarget-mode',eff_retarget_mode])
                subprocess.run([*node_s12,'--check'],check=True,env=environment)
                subprocess.run(node_s12,check=True,env=environment)
                s12_session=(s12_out/'AUTHORING_SESSION').read_text().strip()
                extracted=remote_python(
                    _EXTRACT_STAGE12_FROZEN_SCRIPT,
                    payload=json.dumps(dict(
                        stage12_workspace=str(s12_ws),
                        session=s12_session,
                        remote_frozen_state_path=str(Path(workspace)/f'frozen_object_state_{pass1_cache_digest[:12]}.json'),
                    )).encode('utf-8'),
                    timeout=180,
                )
                frozen_state_remote=extracted['frozen_object_state_path']
            seed_out=Path(workspace)/f'staging_director_seed_{pass1_cache_digest[:12]}'
            seed_payload=dict(
                release_root=str(remote),
                target=str(target),
                frozen_state_path=frozen_state_remote,
                output_dir=str(seed_out),
                model_cache_dir=str(Path(workspace)/'shared_base_probe_cache'/'compiled_models'),
                retarget_mode=eff_retarget_mode,
                stage3_mode=eff_stage3_mode,
                t0_unaided_horizon_s=args.t0_unaided_horizon_s,
                skip_t0_unaided_check=bool(args.skip_t0_unaided_check),
                t0_cache_dir=str(Path(workspace)/f'cache_{pass1_cache_digest[:12]}'/'formal_t0'),
                pre_post_offset_s=float(args.key_process_offset_s),
            )
            seed_res=remote_python(_STAGING_DIRECTOR_SEED_REMOTE_SCRIPT,payload=json.dumps(seed_payload).encode('utf-8'),timeout=1800)
            if seed_res.get('status') != 'seed_ready' or not seed_res.get('seed_state_path'):
                raise RuntimeError(f"staging_director Phase 1A seed failed: {seed_res.get('reason') or seed_res}")
            node_sd=['node',str(HERE/'pi/pass1.mjs'),'--mode','authoring','--machine',str(template),
                '--output',str(out),'--release',str(remote),'--target',str(target),
                '--workspace',str(workspace),'--shared-cache-dir',str(Path(workspace)/'shared_base_probe_cache'),
                '--global-hand-plan','staging_director','--director-max-turns',str(args.director_max_turns),
                '--base-state',str(seed_res['seed_state_path'])]
            if args.author_session:
                node_sd.append('--resume')
            if eff_stage3_mode:
                node_sd.extend(['--stage3-mode',eff_stage3_mode])
            if eff_retarget_mode:
                node_sd.extend(['--retarget-mode',eff_retarget_mode])
            subprocess.run([*node_sd,'--check'],check=True,env=environment)
            subprocess.run(node_sd,check=True,env=environment)
            sub=read(out/'SUBMISSION.json')
            validate_staging_director_submission(sub)
            return sub
        node=['node',str(HERE/'pi/pass1.mjs'),'--mode',mode,'--machine',str(template),
            '--output',str(out),'--release',str(remote),'--target',str(target),
            '--workspace',str(workspace)]
        if refresh_mesh_anchors:
            node.append('--refresh-mesh-anchors')
        if mode=='authoring':
            node.extend(['--shared-cache-dir', str(Path(workspace)/'shared_base_probe_cache')])
        if mode=='authoring' and args.author_session:
            node.append('--resume')
        if mode=='authoring' and eff_stage3_mode:
            node.extend(['--stage3-mode',eff_stage3_mode])
        if mode=='authoring' and eff_retarget_mode:
            node.extend(['--retarget-mode',eff_retarget_mode])
        if mode=='authoring' and args.base_state:
            node.extend(['--base-state',args.base_state])
        subprocess.run([*node,'--check'],check=True,env=environment)
        subprocess.run(node,check=True,env=environment)
        return read(out/'SUBMISSION.json')
    def stage(name,value):
        row=pipeline_event(name, value)
        with (local/'PIPELINE_STATUS.jsonl').open('a') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row,ensure_ascii=False),flush=True)
    def run_status(run,process):
        return remote_python(
            "import json,sys; from pathlib import Path;\n"
            "p=Path(sys.argv[1])/'RESULT.json'\n"
            "prep=p.parent.parent/'REFIT_STATUS.json'\n"
            "d=json.loads(p.read_text()) if p.is_file() else json.loads(prep.read_text()) if prep.is_file() else {}\n"
            "state={k:d.get(k) for k in ('status','error','failed_stage','active_stage','trajectory_request','entity')}\n"
            "state['rejected_plan_reason']=d.get('authoring_pause', {}).get('rejected_plan_reason')\n"
            "if sys.argv[2]:\n"
            "    try: fields=Path('/proc',sys.argv[2],'stat').read_text().rsplit(')',1)[1].split()\n"
            "    except FileNotFoundError: state['process_alive']=False\n"
            "    else: state['process_alive']=fields[0]!='Z' and (not sys.argv[3] or fields[19]==sys.argv[3])\n"
            "print(json.dumps(state))",run,process.get('pid',''),process.get('pid_start') or '')
    def wait_status(run,target,process=None):
        process=process or {}
        saw_running=False
        while True:
            try:
                state=run_status(run,process)
            except (OSError,RuntimeError,subprocess.TimeoutExpired) as error:
                stage('ssh_wait',{'run':str(run),'error':str(error)})
                time.sleep(args.poll_seconds);continue
            stage('pass1',state)
            if state['status']==target:
                return state
            if state['status']=='failed':
                raise RuntimeError(f'Pass-1 engineering failure: {state}')
            saw_running=saw_running or state['status']=='running'
            if target=='awaiting_agent_trajectory' and state['status']=='awaiting_agent_authoring':
                if (saw_running or process.get('status')=='submitted' or state['rejected_plan_reason']
                        or state.get('process_alive') is False):
                    raise RuntimeError(f'Pass-1 authoring returned without publishing: {state}')
            if state.get('process_alive') is False:
                raise RuntimeError(f"Pass-1 process exited before {target}: {state}. See {process.get('log')}.")
            time.sleep(args.poll_seconds)
    launch=None
    published_deployment=remote/'DEPLOYMENT.json'
    if args.author_run or args.published_pass1:
        run=Path(args.author_run or args.published_pass1)
        if not run.is_absolute():
            parser.error('--author-run must be an absolute remote path')
        workspace=(Path(compute['root']).parent/'workflows'/('pass2_'+local.name) if args.published_pass1
                   else run.parent/('astra_author_'+local.name))
    elif args.cached_frontend:
        workspace = Path(remote_python(
            "import json,sys,tempfile; print(json.dumps(tempfile.mkdtemp(prefix='semantic_rgb.',dir=sys.argv[1])))",
            compute['root']))
        run = workspace / 'run'
        stage('pass1_production_config', pass1_config_doc)
        seed_retarget(workspace)
        submission = cloud('authoring', Path(args.cached_frontend), workspace)
        if eff_global_hand_plan == 'auto_geometry':
            validate_auto_geometry_submission(submission)
            run = Path(submission['trajectory_request']['path']).parent
        elif eff_global_hand_plan == 'staging_director':
            validate_staging_director_submission(submission)
            run = Path(submission['trajectory_request']['path']).parent
        stage('authoring', submission)
    elif args.refit_from:
        cache=remote_python("""
import json,sys,tempfile
from pathlib import Path
release,old,map_root=map(Path,sys.argv[1:4])
sys.path.insert(0,str(release/'tools'))
from refit_cached_video import cached_sources,write
sources=cached_sources(old)
work=Path(tempfile.mkdtemp(prefix='astra_cached_refit.',dir=map_root))
write(work/'ANCHOR_SOURCE.json',sources)
print(json.dumps(dict(workspace=str(work),video=sources['video']['path'])))
""",remote,args.refit_from,compute['root'])
        anchor_receipt=''
        if args.refresh_mesh_anchors:
            chosen=cloud('hints',cache['video'],cache['workspace'],refresh_mesh_anchors=True)
            anchor_receipt=json.dumps(chosen['anchor_review'])
            stage('mesh_anchor_review',chosen)
        cached=remote_python("""
import json,subprocess,sys
from pathlib import Path
release,old,work=map(Path,sys.argv[1:4])
with (work/'PASS1.log').open('xb',buffering=0) as log:
    cmd=[sys.executable,'-B',str(release/'tools/refit_cached_video.py'),str(old),str(work)]
    if sys.argv[4]:cmd.append(sys.argv[4])
    proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=release)
    print(json.dumps(dict(pid=proc.pid,run=str(work/'run'),workspace=str(work),log=log.name,
                          components=str(work/'assembly'/'SCENE.json'))))
""",remote,args.refit_from,cache['workspace'],anchor_receipt)
        run=Path(cached['run'])
        workspace=Path(cached['workspace'])
        launch=cached
        stage('pass1_started',launch)
    else:
        workspace=Path(remote_python(
            "import json,sys,tempfile; print(json.dumps(tempfile.mkdtemp(prefix='astra_rgb.',dir=sys.argv[1])))",
            compute['root']))
        file=Path(args.video)
        if file.is_file():
            file=file.resolve()
            suffix=file.suffix.lower()
            remote_video=workspace/('input'+suffix)
            subprocess.run(['scp','-q',*ssh_options[1:],'--',str(file),
                            host+':'+str(remote_video)],check=True)
        else:
            if not file.is_absolute():
                raise FileNotFoundError(file)
            remote_video=file
        hints=cloud('hints',remote_video,workspace)['hints']['path']
        remote_known_meshes=None
        if args.known_meshes is not None:
            km_path=Path(args.known_meshes)
            if km_path.is_file():
                pipeline_dir=str((project/'code/pipeline') if (project/'code/pipeline').is_dir() else (project/'pipeline'))
                if pipeline_dir not in sys.path:
                    sys.path.insert(0,pipeline_dir)
                from frontend.known_meshes import validate_known_meshes
                validated_km=validate_known_meshes(km_path.resolve())
                remote_km_dir=workspace/'known_meshes'
                remote_python("from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(parents=True,exist_ok=True); print('null')",remote_km_dir)
                remote_manifest={}
                for entity,info in validated_km['entities'].items():
                    remote_obj=remote_km_dir/(entity+'.obj')
                    subprocess.run(['scp','-q',*ssh_options[1:],'--',info['path'],host+':'+str(remote_obj)],check=True)
                    remote_manifest[entity]=dict(path=str(remote_obj),sha256=info['sha256'],
                                                 scale_to_m=info['scale_to_m'],units=info['units'])
                remote_known_meshes=remote_km_dir/'KNOWN_MESHES.json'
                remote_python("from pathlib import Path; import sys; Path(sys.argv[1]).write_text(sys.stdin.read()); print('null')",
                              remote_known_meshes,payload=json.dumps(remote_manifest,indent=2,ensure_ascii=False)+'\n')
            else:
                if not km_path.is_absolute():
                    raise FileNotFoundError(km_path)
                remote_known_meshes=km_path
        run=workspace/'run'
        launch=remote_python(
            "import json,subprocess,sys; from pathlib import Path; "
            "r,v,h,o=map(Path,sys.argv[1:5]); km=sys.argv[5]; d=json.loads((r/'DEPLOYMENT.json').read_text()); "
            "log=(o.parent/'PASS1.log').open('xb',buffering=0); "
            "cmd=[d['joint_python'],'-B',str(r/'pipeline/run.py'),'--video',str(v),"
            "'--deployment',str(r/'DEPLOYMENT.json'),'--hints',str(h),'--output',str(o),'--agent-trajectory']; "
            "cmd=cmd+(['--known-meshes',km] if km else []); "
            "p=subprocess.Popen(cmd,"
            "cwd=r,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); "
            "print(json.dumps({'pid':p.pid,'run':str(o),'log':log.name}))",
            remote,remote_video,hints,run,str(remote_known_meshes) if remote_known_meshes is not None else '')
        stage('pass1_started',launch)
    if args.published_pass1:
        completed=run_status(run,{})
        if completed['status']!='awaiting_agent_trajectory':
            raise ValueError('Published Pass-1 input has no trajectory request')
        published=remote_python("""
import hashlib,json,sys
from pathlib import Path
run=Path(sys.argv[1]); expected_rel=Path(sys.argv[2])
for cand in (expected_rel, expected_rel/'pass1', expected_rel/'pipeline'):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
try:
    from pass1.deployment_policy import deployment_policy_body as policy_body
except ImportError:
    from deployment_policy import deployment_policy_body as policy_body
record=json.loads((run/'PLAN.json').read_text())['inputs']['deployment']
path=Path(record['path']).resolve(strict=True)
with path.open('rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!=record['sha256']:
        raise ValueError('Published deployment hash changed')
same_release=(path.parent==expected_rel.resolve())
same_policy=(same_release or policy_body(path)==policy_body(expected_rel/'DEPLOYMENT.json'))
print(json.dumps({'record':record,'same_release':same_release,'same_policy':same_policy}))
""",run,remote)
        if not published.get('same_policy'):
            raise ValueError('Published Pass-1 deployment policy differs from target Pass-2 Release')
        published_deployment=Path(published['record']['path'])
    elif args.cached_frontend:
        if eff_global_hand_plan == 'auto_geometry':
            validate_auto_geometry_submission(submission)
            completed = submission.get('result') or dict(
                status='awaiting_agent_trajectory',
                trajectory_request=submission['trajectory_request'],
            )
        elif eff_global_hand_plan == 'staging_director':
            validate_staging_director_submission(submission)
            completed = submission.get('result') or dict(
                status='awaiting_agent_trajectory',
                trajectory_request=submission['trajectory_request'],
            )
        else:
            if not isinstance(submission, dict) or 'result' not in submission:
                raise RuntimeError(f'Pass-1 authoring submission missing result: {submission!r}')
            completed = submission['result']
    else:
        wait_status(run,'awaiting_agent_authoring',launch)
        stage('pass1_production_config', pass1_config_doc)
        submission=cloud('authoring',run,workspace)
        if eff_global_hand_plan == 'auto_geometry':
            validate_auto_geometry_submission(submission)
            run = Path(submission['trajectory_request']['path']).parent
        elif eff_global_hand_plan == 'staging_director':
            validate_staging_director_submission(submission)
            run = Path(submission['trajectory_request']['path']).parent
        stage('authoring',submission)
        completed=wait_status(run,'awaiting_agent_trajectory',submission)
    if args.pass1_video_out or args.pass1_only:
        receipt=remote_python("""
import hashlib,json,sys
from pathlib import Path
run,expected_deployment=map(Path,sys.argv[1:3])
def read(p):return json.loads(p.read_text())
def check(ref):
    path=Path(ref['path']).resolve(strict=True)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=ref['sha256']:raise ValueError('Changed reference artifact: '+str(path))
    return path
deployment=check(read(run/'PLAN.json')['inputs']['deployment'])
if deployment!=expected_deployment:raise ValueError('Published reference must bind the verified producer deployment')
ref=read(run/'RESULT.json')['trajectory_request']
video=read(check(ref))['reference_video']
check(video)
print(json.dumps(dict(trajectory_request=ref,reference_video=video)))
""",run,published_deployment)
        if args.pass1_video_out:
            output=args.pass1_video_out.resolve()
            if output.exists():raise FileExistsError(output)
            output.parent.mkdir(parents=True,exist_ok=True)
            temporary=output.with_suffix('.partial')
            remote_path=receipt['reference_video']['path']
            subprocess.run(['scp','-q',*ssh_options[1:],'--',host+':'+remote_path,str(temporary)],check=True)
            digest=hashlib.sha256()
            with temporary.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
            if digest.hexdigest()!=receipt['reference_video']['sha256']:raise ValueError('Reference video copy failed its SHA-256 check')
            temporary.replace(output)
            receipt['local_video']=str(output)
        stage('pass1_published',receipt)
        if args.pass1_only:
            print(json.dumps(receipt,ensure_ascii=False))
            return
    pass2=local/'pass2'
    cli=[sys.executable,'-B',str(project/'pipeline.py')]
    snapshot_worker=(HERE/'tools/observe_pass2.py').read_text()
    resumable = {'awaiting_decision','decision_ready','checkpointed','resource_waiting','worker_lost'}
    terminal = resumable | {'cancelled','failed','engineering_blocked','budget_exhausted','superseded'}
    last_recovery = None
    relay_count = 0
    last_relay_head_rev = None
    last_relay_ref_s = None
    consecutive_no_progress_relays = 0
    ready = None
    alternating_enabled = bool(args.alternating_stage3_pass2)

    def _finish_short_horizon_stop(remote_run_path: str, head_doc: dict):
        replay_dir = str(Path(remote_run_path) / 'repair' / 'prefix_replays' / f'stop_rev_{int(head_doc.get("revision") or 0)}')
        report = remote_python(
            _INDEPENDENT_PREFIX_REPLAY_REMOTE_SCRIPT,
            payload=canonical(dict(
                remote_run=str(remote_run_path),
                output_dir=replay_dir,
                target_stop_reference_s=args.stop_after_reference_s,
            )),
            timeout=1200,
        )
        (local / 'SHORT_HORIZON_STOP_REPORT.json').write_bytes(canonical(report) + b'\n')
        stage('stop_after_reference_s_reached', report)
        print(json.dumps(report, ensure_ascii=False))
        return report
    alternating_clock = None
    alternating_frozen_state = str(args.base_state) if args.base_state else None
    alternating_target = str(args.cached_frontend) if args.cached_frontend else None
    alternating_window_idx = 0
    active_stage3_meta = None

    def _run_stage3_window_and_install(*, start_time_s: float, real_end_ctx: dict | None, remote_run_path: str):
        nonlocal alternating_window_idx
        if alternating_clock is None:
            raise RuntimeError('Alternating clock metadata was not initialized')
        w_idx = alternating_window_idx
        win_spec = compute_stage3_window_spec(
            alternating_clock['source_frames'],
            alternating_clock['time_s'],
            start_time_s=start_time_s,
            window_s=float(args.stage3_window_s),
            lookahead_buffer_s=float(args.stage3_lookahead_buffer_s),
            window_index=w_idx,
        )
        s3_local_dir = local / 'stage3_windows' / f'win_{w_idx:03d}'
        s3_remote_ws = Path(workspace) / f'stage3_win_{w_idx:03d}'
        node_s3 = [
            'node', str(HERE / 'pi/pass1.mjs'),
            '--mode', 'authoring',
            '--machine', str(template),
            '--output', str(s3_local_dir),
            '--release', str(remote),
            '--target', str(alternating_target),
            '--workspace', str(s3_remote_ws),
            '--shared-cache-dir', str(Path(workspace) / 'shared_base_probe_cache'),
            '--base-state', str(alternating_frozen_state),
            '--stage3-window', json.dumps(win_spec, separators=(',', ':')),
        ]
        if eff_stage3_mode:
            node_s3.extend(['--stage3-mode', eff_stage3_mode])
        if eff_retarget_mode:
            node_s3.extend(['--retarget-mode', eff_retarget_mode])
        if isinstance(real_end_ctx, dict) and real_end_ctx.get('real_end_context_path'):
            node_s3.extend(['--real-end-context', str(real_end_ctx['real_end_context_path'])])
        stage('alternating_stage3_started', {
            'window_index': w_idx,
            'stage3_window': win_spec,
            'real_end_state_sha256': (real_end_ctx or {}).get('state_sha256'),
            'real_end_reference_time_s': (real_end_ctx or {}).get('reference_time_s'),
            'local_dir': str(s3_local_dir),
            'remote_workspace': str(s3_remote_ws),
        })
        if w_idx == 0 and args.initial_window_draft:
            config = dict(release=str(remote), target=str(alternating_target), workspace=str(s3_remote_ws),
                          shared_base_probe_cache_dir=str(Path(workspace) / 'shared_base_probe_cache'),
                          stage3_window=win_spec, base_state_path=str(alternating_frozen_state),
                          stage3_mode=eff_stage3_mode, retarget_mode=eff_retarget_mode,
                          real_end_context_path=real_end_ctx['real_end_context_path'])
            sub_doc = remote_python(_REVALIDATE_INITIAL_DRAFT, payload=canonical(dict(
                config=config, source=args.initial_window_draft)), timeout=600)
            s3_local_dir.mkdir(parents=True, exist_ok=False)
            (s3_local_dir / 'REVALIDATION.json').write_bytes(canonical(sub_doc))
            stage('initial_draft_revalidated', sub_doc)
        else:
            subprocess.run([*node_s3, '--check'], check=True, env=environment)
            subprocess.run(node_s3, check=True, env=environment)
            sub_doc = read(s3_local_dir / 'SUBMISSION.json')
        draft_path = sub_doc.get('draft_path')
        if not draft_path:
            raise RuntimeError(f'Stage 3 window {w_idx} completed without draft_path in SUBMISSION.json: {sub_doc}')
        installed = remote_python(
            _INSTALL_STAGE3_LOCAL_REMOTE_SCRIPT,
            payload=json.dumps({
                'remote_run': str(remote_run_path),
                'window_draft_path': str(draft_path),
                'window_index': w_idx,
                'real_end_state_sha256': (real_end_ctx or {}).get('state_sha256'),
                'real_end_reference_time_s': (real_end_ctx or {}).get('reference_time_s'),
                'real_end_actual_time_s': (real_end_ctx or {}).get('actual_time_s'),
            }).encode('utf-8'),
            timeout=180,
        )
        alternating_window_idx += 1
        stage('alternating_stage3_installed', {
            'window_index': w_idx,
            'draft_id': installed.get('draft_id'),
            'draft_sha256': installed.get('draft_sha256'),
            'coverage_reference_s': installed.get('coverage_reference_s'),
            'verification_status': installed.get('verification_status'),
            'real_end_state_sha256': installed.get('real_end_state_sha256'),
        })
        return installed

    def drive_alternating(remote_run, handoff=None):
        """Use the same state machine for launch, recovery and relay."""
        from pipeline import breakpoint_note
        refresh = (handoff or {}).get('request_stage3_refinement') is True
        installed = False
        last_install_revision = None
        while True:
            decision = remote_python(_ADVANCE_REMOTE_SCRIPT, payload=canonical(dict(
                remote_run=str(remote_run), stop_s=effective_stop_after_s, refresh=refresh)), timeout=600)
            refresh = False
            stage('alternating_decision', decision)
            phase, info = decision['phase'], decision['head']
            if phase == 'stop':
                print(json.dumps(decision, ensure_ascii=False))
                return None
            if phase == 'finish':
                result = remote_python(_FINISH_REMOTE_SCRIPT, remote_run, info['revision'], timeout=3600)
                stage('alternating_finish', result)
                state = remote_python(snapshot_worker, remote_run)
                if not state['final'] or not state['deliveries']:
                    raise RuntimeError('Independent replay did not produce both review and delivery')
                (local/'FINAL_REVIEWS.json').write_bytes(canonical(state['final']))
                (local/'DELIVERIES.json').write_bytes(canonical(state['deliveries']))
                record_pass1_skill_feedback_best_effort(author_dir=author_dir, local=local, final=state['final'],
                    deliveries=state['deliveries'], remote_run=remote_run, compute=compute,
                    remote_python=remote_python, stage=stage, ready=ready)
                print(json.dumps(dict(final=state['final'], deliveries=state['deliveries']), ensure_ascii=False))
                return None
            if phase == 'pass2':
                focus = alternating_focus(decision, effective_stop_after_s)
                focus_path = pass2 / 'BREAKPOINT_BRIEF.json'
                tmp = focus_path.with_suffix('.tmp')
                tmp.write_bytes(canonical(focus))
                tmp.replace(focus_path)
                stage('alternating_pass2_focus', dict(note=breakpoint_note(focus)))
                return info, installed, focus
            if phase != 'stage3':
                raise RuntimeError(f'Unknown alternating phase {phase}')
            if last_install_revision == info['revision']:
                raise RuntimeError('Fresh Stage 3 draft failed to bind to the unchanged execution head')
            output = str(Path(workspace) / f'real_end_context_win_{alternating_window_idx:03d}.json')
            end = remote_python(_EXPORT_PASS2_REAL_END_REMOTE_SCRIPT,
                payload=canonical(dict(remote_run=str(remote_run), out_json=output)), timeout=180)
            if end['head_revision'] != info['revision'] or end['state_sha256'] != info['state_sha256']:
                raise RuntimeError('Execution head changed before Stage 3')
            stage('alternating_real_end_exported', end)
            _run_stage3_window_and_install(start_time_s=end['reference_time_s'], real_end_ctx=end,
                                           remote_run_path=remote_run)
            last_install_revision = info['revision']
            installed = True

    if alternating_enabled:
        if args.published_pass1:
            seed_retarget(workspace)
        extracted_frozen_path = str(Path(workspace) / 'alternating_frozen_object_state.json') if not alternating_frozen_state else ''
        alternating_clock = remote_python(_READ_CLIP_CLOCK_REMOTE_SCRIPT, run, extracted_frozen_path, timeout=180)
        if not alternating_target:
            alternating_target = alternating_clock.get('frontend_manifest_path')
        if not alternating_frozen_state:
            alternating_frozen_state = alternating_clock.get('frozen_object_state_path')
        if not eff_stage3_mode and alternating_clock.get('stage3_mode'):
            eff_stage3_mode = str(alternating_clock['stage3_mode'])
        if not eff_retarget_mode and alternating_clock.get('retarget_mode'):
            eff_retarget_mode = str(alternating_clock['retarget_mode'])
        if not alternating_target or not alternating_frozen_state:
            raise ValueError('Alternating Stage3<->Pass2 mode requires resolvable frontend_manifest and frozen Stage 2 state')

    if args.resume_pass2:
        stop_existing = find_budget_stop(pass2)
        if stop_existing is not None:
            raise ValueError(f'Cannot --resume-pass2: durable budget stop recorded at {stop_existing}')
        remote_run=read(pass2/'COMPUTE.json')['run_root']
        head_info = remote_python(_PASS2_HEAD_REMOTE_SCRIPT, remote_run)
        if head_info.get('budget_stopped'):
            raise ValueError('Cannot --resume-pass2: remote budget account is already stopped')
        if not alternating_enabled and head_reached_stop_target(head_info, args.stop_after_reference_s):
            _finish_short_horizon_stop(remote_run, head_info)
            return
        eff_resume_relay_policy = dict(relay_policy) if isinstance(relay_policy, dict) else {}
        if alternating_enabled:
            # Recover active Stage-3 draft & next window index cleanly on --resume-pass2 so we never collide on win_000.
            s3_probe = remote_python(_READ_ACTIVE_STAGE3_REMOTE_SCRIPT, remote_run, timeout=120)
            if isinstance(s3_probe, dict) and s3_probe.get('present') and isinstance(s3_probe.get('meta'), dict):
                active_stage3_meta = s3_probe['meta']
            win_root = local / 'stage3_windows'
            if win_root.is_dir():
                win_nums = []
                for wd in win_root.glob('win_*'):
                    try:
                        win_nums.append(int(wd.name.split('_', 1)[1]))
                    except Exception:
                        pass
                if win_nums:
                    alternating_window_idx = max(win_nums) + 1
            if isinstance(active_stage3_meta, dict) and active_stage3_meta.get('window_index') is not None:
                alternating_window_idx = max(alternating_window_idx, int(active_stage3_meta['window_index']) + 1)
            resumed = drive_alternating(remote_run)
            if resumed is None:
                return
            head_info, _, _ = resumed
        existing_ctrls = sorted((pass2/'controllers').glob('relay_*')) if (pass2/'controllers').is_dir() else []
        relay_count = len(existing_ctrls)
        prev_ctrl_dir = existing_ctrls[-1] if existing_ctrls else pass2
        relay_cmd = [*cli, 'new-controller', '--local-run', str(pass2), '--relay-reason', 'resume_pass2_relay', '--previous-controller-dir', str(prev_ctrl_dir)]
        relay_cmd.extend(_relay_policy_cli_args(eff_resume_relay_policy, for_new_controller=True, explicit_disable_max_turns=explicit_disable_max_turns, stop_after_reference_s=args.stop_after_reference_s))
        relay_proc = subprocess.run(relay_cmd, capture_output=True, text=True, check=True)
        relay_res = json.loads(relay_proc.stdout)
        active_pass2_dir = Path(relay_res['local_run'])
        relay_count += 1
        last_relay_head_rev = int((head_info or {}).get('revision') or 0)
        last_relay_ref_s = (head_info or {}).get('reference_time_s')
        stage('pass2_session_relay', {
            'relay_count': relay_count,
            'max_relays': args.max_pass2_relays,
            'relay_reason': 'resume_pass2_relay',
            'head_revision': last_relay_head_rev,
            'pending_execution': (head_info or {}).get('pending_execution'),
            'reference_time_s': (head_info or {}).get('reference_time_s'),
            'qualified_committed_reference_time_s': (head_info or {}).get('qualified_committed_reference_time_s'),
            'peak_committed_reference_s': (head_info or {}).get('peak_committed_reference_s'),
            'final_committed_reference_s': (head_info or {}).get('final_committed_reference_s'),
            'independent_replay_end_s': (head_info or {}).get('independent_replay_end_s'),
            'rewind_count': (head_info or {}).get('rewind_count'),
            'task_end_s': (head_info or {}).get('task_end_s'),
            'reached_task_end': bool((head_info or {}).get('reached_task_end')),
            'session_horizon_hint_s': eff_resume_relay_policy.get('relay_horizon_s'),
            'relay_policy': eff_resume_relay_policy,
            'local_run': str(active_pass2_dir),
            'guardian_pid': relay_res.get('guardian_pid'),
        })
    else:
        bridge=workspace/'frozen_protocol'
        clean={key:value for key,value in read(template).items() if key not in ('network','codex_auth_path','transport')}
        ready=remote_python(
            "import json,subprocess,sys; from pathlib import Path; "
            "r,request,w,o=map(Path,sys.argv[1:5]); sh=sys.argv[5] if len(sys.argv)>5 and sys.argv[5] else ''; "
            "w.mkdir(parents=True,exist_ok=True); "
            "t=w/'MACHINE_TEMPLATE.json'; t.open('x').write(sys.stdin.read()); "
            "runtime=r/'DEPLOYMENT.json'; "
            "cmd=[sys.executable,'-B',str(r/'tools/prepare_from_pass1.py'),'--request',str(request),"
            "'--deployment',str(runtime),'--machine',str(t),'--output',str(o)]; "
            "cmd.extend(['--strategy-handoff',sh]) if sh else None; "
            "subprocess.run(cmd,check=True,stdout=sys.stderr); print((o/'RUN_MACHINE.json').read_text())",
            remote,completed['trajectory_request']['path'],workspace,bridge,args.strategy_handoff or '',
            payload=canonical(clean),timeout=600)
        local_machine=local/'RUN_MACHINE.json'
        local_machine.write_bytes(canonical(ready)+b'\n')
        started_relay_policy = dict(relay_policy) if isinstance(relay_policy, dict) else {}
        prep_cmd = [*cli, 'prepare', '--local-run', str(pass2), '--machine', str(local_machine),
                    *_relay_policy_cli_args(relay_policy, for_new_controller=False,
                                            explicit_disable_max_turns=explicit_disable_max_turns,
                                            stop_after_reference_s=args.stop_after_reference_s)]
        subprocess.run(prep_cmd, check=True)
        prompt_path = pass2 / 'PROMPT.txt'
        if alternating_enabled:
            from pipeline import breakpoint_note
            remote_run = read(pass2/'COMPUTE.json')['run_root']
            initial = drive_alternating(remote_run)
            if initial is None:
                return
            head_info, _, focus = initial
            session = read(pass2/'SESSION.json')
            session['alternating_focus'] = focus
            (pass2/'SESSION.json').write_bytes(canonical(session))
            with prompt_path.open('a') as stream:
                print(breakpoint_note(focus), file=stream)
        elif args.pass2_relay_horizon_s is not None:
            with prompt_path.open('a') as stream:
                print(_session_horizon_advisory_line(args.pass2_relay_horizon_s), file=stream)
        subprocess.run([sys.executable,'-B',str(HERE/'tools/check_pass2.py'),str(pass2),str(project)],
                       env=environment,check=True)
        subprocess.run([*cli,'start','--local-run',str(pass2)],check=True)
        remote_run=read(pass2/'COMPUTE.json')['run_root']
        stage('pass2_started',{'remote_run':remote_run,'local_run':str(pass2),
                               'pass2_relay_horizon_s':started_relay_policy.get('relay_horizon_s', args.pass2_relay_horizon_s),
                               'relay_policy':started_relay_policy,
                               'max_pass2_relays':args.max_pass2_relays,
                               'hints_model_usage':usage(local/'hints/usage.jsonl'),
                               'author_model_usage':usage(author_dir/'usage.jsonl')})
        active_pass2_dir = pass2
    while True:
        status_file=active_pass2_dir/'CONTROLLER.json'
        status=read(status_file) if status_file.is_file() else {}
        try:
            state=remote_python(snapshot_worker,remote_run)
        except (OSError,RuntimeError,subprocess.TimeoutExpired) as error:
            stage('ssh_wait',{'run':remote_run,'error':str(error)})
            time.sleep(args.poll_seconds);continue
        final=state['final']
        deliveries=state['deliveries']
        active=state['active_job']
        stage('pass2',{'controller':status.get('status'),'active_job':active,
                       'active_controller':str(active_pass2_dir),'relay_count':relay_count,
                       'controller_ready':(active_pass2_dir/'CONTROLLER_READY.json').is_file(),
                       'iteration':state['iteration'],'daemon':state['daemon'],
                       'model_usage':aggregate_pass2_usage(pass2),'final_review_count':len(final),
                       'delivery_count':len(deliveries)})
        job_status = None
        if active:
            try:
                polled=subprocess.run([*cli,'status','--local-run',str(active_pass2_dir),'--job-id',active],
                                      capture_output=True,text=True,check=False,timeout=130)
                if polled.returncode==0:
                    (local/'JOB_STATUS.json').write_text(polled.stdout)
                    response=json.loads(polled.stdout)
                    if not response.get('isError'):
                        job_status=json.loads(response['content'][0]['text'])
            except (OSError,subprocess.TimeoutExpired,json.JSONDecodeError) as error:
                stage('ssh_wait',{'run':remote_run,'job_id':active,'error':str(error)})
        if final and deliveries and status.get('status') in ('returned','failed'):
            (local/'FINAL_REVIEWS.json').write_text(json.dumps(final,indent=2,ensure_ascii=False)+'\n')
            (local/'DELIVERIES.json').write_text(json.dumps(deliveries,indent=2,ensure_ascii=False)+'\n')
            record_pass1_skill_feedback_best_effort(
                author_dir=author_dir,local=local,final=final,deliveries=deliveries,
                remote_run=remote_run,compute=compute,remote_python=remote_python,
                stage=stage,ready=ready)
            print(json.dumps(dict(final=final,deliveries=deliveries),ensure_ascii=False))
            return
        if status.get('status') in ('returned','failed'):
            if active and (job_status is None or job_status.get('worker_active') or job_status.get('status') not in terminal):
                time.sleep(args.poll_seconds)
                continue
            if active and job_status.get('status') in resumable:
                key=tuple(job_status.get(name) for name in ('job_id','status','control_revision',
                          'attempt_generation','episode_revision','yield_sequence','event_sequence'))
                if key!=last_recovery:
                    last_recovery=key
                    stage('pass2_controller_resume',{'job_id':active,'status':job_status['status'],'local_run':str(active_pass2_dir)})
                    subprocess.run([*cli,'resume','--local-run',str(active_pass2_dir)],check=True)
                    time.sleep(args.poll_seconds)
                    continue
            budget_stop_path = find_budget_stop(pass2)
            head_info = None
            if budget_stop_path is None:
                try:
                    head_info = remote_python(_PASS2_HEAD_REMOTE_SCRIPT, remote_run)
                except (OSError,subprocess.TimeoutExpired) as error:
                    stage('ssh_wait',{'run':remote_run,'operation':'head_inspect','error':str(error)})
                    time.sleep(args.poll_seconds)
                    continue
            handoff_file = active_pass2_dir / 'SESSION_HANDOFF.json'
            session_handoff = None
            if handoff_file.is_file():
                try:
                    session_handoff = read(handoff_file)
                except Exception:
                    session_handoff = None
            if not alternating_enabled and budget_stop_path is None and head_reached_stop_target(head_info, args.stop_after_reference_s):
                _finish_short_horizon_stop(remote_run, head_info)
                return
            stage3_refinement_installed = False
            eff_relay_policy = dict(relay_policy or {})
            if alternating_enabled and budget_stop_path is None:
                if (relay_count >= args.max_pass2_relays or
                        (last_relay_head_rev == head_info['revision'] and not head_info['pending_execution']
                         and consecutive_no_progress_relays >= DEFAULT_MAX_NO_PROGRESS_RELAYS_PER_HEAD_REV)):
                    raise RuntimeError('Alternating relay limit reached before another trial')
                next_focus = drive_alternating(remote_run, session_handoff)
                if next_focus is None:
                    return
                head_info, stage3_refinement_installed, _ = next_focus

            should_relay, relay_reason, relay_diag = decide_pass2_relay(
                controller_status=status,
                head_info=head_info,
                budget_stop_path=budget_stop_path,
                relay_count=relay_count,
                max_relays=args.max_pass2_relays,
                last_relay_head_rev=last_relay_head_rev,
                last_relay_ref_s=last_relay_ref_s,
                relay_horizon_s=eff_relay_policy.get('relay_horizon_s') if eff_relay_policy else None,
                relay_max_turns=eff_relay_policy.get('relay_max_turns') if eff_relay_policy else None,
                relay_context_tokens=eff_relay_policy.get('relay_context_tokens') if eff_relay_policy else None,
                stop_after_reference_s=args.stop_after_reference_s,
                session_handoff=session_handoff,
                consecutive_no_progress_relays=consecutive_no_progress_relays,
                stage3_refinement_installed=stage3_refinement_installed,
            )
            if should_relay:
                head_rev = int((head_info or {}).get('revision') or 0)
                cur_ref_s = (head_info or {}).get('reference_time_s')
                pending_exec = (head_info or {}).get('pending_execution')
                regressed = (
                    last_relay_ref_s is not None
                    and isinstance(cur_ref_s, (int, float))
                    and not isinstance(cur_ref_s, bool)
                    and float(cur_ref_s) < float(last_relay_ref_s) - 1e-9
                )
                if last_relay_head_rev is not None and (head_rev <= last_relay_head_rev or regressed) and not pending_exec:
                    consecutive_no_progress_relays += 1
                else:
                    consecutive_no_progress_relays = 0
                prev_ctrl_dir = active_pass2_dir
                relay_cmd = [
                    *cli,
                    'new-controller',
                    '--local-run',
                    str(pass2),
                    '--relay-reason',
                    relay_reason,
                    '--previous-controller-dir',
                    str(prev_ctrl_dir),
                ]
                relay_cmd.extend(_relay_policy_cli_args(eff_relay_policy, for_new_controller=True, explicit_disable_max_turns=explicit_disable_max_turns, stop_after_reference_s=args.stop_after_reference_s))
                relay_proc = subprocess.run(relay_cmd, capture_output=True, text=True, check=True)
                relay_res = json.loads(relay_proc.stdout)
                active_pass2_dir = Path(relay_res['local_run'])
                relay_count += 1
                last_relay_head_rev = head_rev
                last_relay_ref_s = cur_ref_s
                last_recovery = None
                stage('pass2_session_relay', {
                    'relay_count': relay_count,
                    'max_relays': args.max_pass2_relays,
                    'relay_reason': relay_reason,
                    'head_revision': head_rev,
                    'head_regressed': regressed,
                    'pending_execution': pending_exec,
                    'reference_time_s': cur_ref_s,
                    'qualified_committed_reference_time_s': (head_info or {}).get('qualified_committed_reference_time_s'),
                    'peak_committed_reference_s': (head_info or {}).get('peak_committed_reference_s'),
                    'final_committed_reference_s': (head_info or {}).get('final_committed_reference_s'),
                    'independent_replay_end_s': (head_info or {}).get('independent_replay_end_s'),
                    'rewind_count': (head_info or {}).get('rewind_count'),
                    'task_end_s': (head_info or {}).get('task_end_s'),
                    'reached_task_end': bool((head_info or {}).get('reached_task_end')),
                    'session_horizon_hint_s': eff_relay_policy.get('relay_horizon_s', args.pass2_relay_horizon_s),
                    'relay_policy': eff_relay_policy,
                    'stage3_refinement_installed': stage3_refinement_installed,
                    'session_handoff_present': isinstance(session_handoff, dict),
                    'consecutive_no_progress_relays': consecutive_no_progress_relays,
                    'local_run': str(active_pass2_dir),
                    'guardian_pid': relay_res.get('guardian_pid'),
                })
                time.sleep(args.poll_seconds)
                continue
            raise RuntimeError(f'The controller ended before both independent FINAL_REVIEW.json and DELIVERY.json ({relay_diag})')
        time.sleep(args.poll_seconds)


if __name__=='__main__':
    main()
