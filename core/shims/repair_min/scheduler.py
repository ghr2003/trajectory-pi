"""Minimal source_inputs helper for final_review.evaluate_replay."""
from .common import checked, read, require


def source_inputs(frozen):
    request = read(frozen["request_path"])
    require(request.get("bundle"), "binding_mismatch", "Repair needs the published two-hand scene bundle")
    bundle_path = checked(request["bundle"])
    bundle = read(bundle_path)
    arts = bundle["artifacts"]
    base = bundle_path.parent
    return (
        str(checked(arts["clip"], base).parent),
        str(checked(arts["config"], base)),
        str(checked(arts["reference"], base)),
    )
