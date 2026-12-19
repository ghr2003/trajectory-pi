"""One default capability boundary shared by catalog and server dispatch."""
from .errors import require

WORKBENCH_V2_TOOLS = (
    'python',
    'commit',
    'rewind',
    'finish',
)
DEFAULT_PASS2_DIAGNOSTICS = ()
LEGACY_UNASSISTED_DIAGNOSTICS = (
    'trajectory_inspect_scene_python',
    'trajectory_digit_contacts',
    'trajectory_wrench',
    'trajectory_inspect_contact_patch',
    'trajectory_slide_along_surface',
    'trajectory_probe_local_response',
    'trajectory_check_continuation',
)
UNASSISTED_DIAGNOSTICS = DEFAULT_PASS2_DIAGNOSTICS + LEGACY_UNASSISTED_DIAGNOSTICS
WORKBENCH_TOOLS = (
    'trajectory_admit_and_commit',
    'trajectory_rewind_checkpoint',
)
OBJECTIVE_LIBRARY_TOOLS = (
    'trajectory_objective_search',
    'trajectory_objective_record',
    'trajectory_objective_verdict',
)
SKILL_LIBRARY_TOOLS = (
    'trajectory_skill_search',
    'trajectory_skill_record',
    'trajectory_skill_verdict',
)
WORKBENCH_DEFAULT_ALLOWLIST = WORKBENCH_V2_TOOLS
DEFAULT_TOOLS = (
    frozenset('''trajectory_repair_plan trajectory_repair_run trajectory_repair_read trajectory_repair_decide trajectory_execute_prefix trajectory_finish trajectory_capabilities trajectory_state trajectory_read trajectory_resolve_reference trajectory_observe trajectory_video trajectory_experience_search trajectory_experience_read trajectory_experience_record trajectory_document'''.split())
    | frozenset(UNASSISTED_DIAGNOSTICS)
    | frozenset(WORKBENCH_TOOLS)
    | frozenset(OBJECTIVE_LIBRARY_TOOLS)
    | frozenset(SKILL_LIBRARY_TOOLS)
    | frozenset(WORKBENCH_V2_TOOLS)
)
def allowed_tools(config=None):
    configured=(config or {}).get('repair',{}).get('tool_allowlist')
    if configured is None:return DEFAULT_TOOLS
    require(set(configured)<=DEFAULT_TOOLS,'binding_mismatch','Configured tools expand the default repair authority')
    return DEFAULT_TOOLS.intersection(configured)
