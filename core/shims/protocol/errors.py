"""Typed engineering failures, separate from candidate physical outcomes."""


class ProtocolError(ValueError):
    def __init__(self, code, message, *, stage="validation", retryability="after_input_change",
                 bound_inputs=None, partial_artifact_refs=None, recovery_action=None, contract_help=None):
        super().__init__(message)
        self.code = code
        self.report = dict(
            code=code, message=message, stage=stage, retryability=retryability,
            bound_inputs=bound_inputs or {}, partial_artifact_refs=partial_artifact_refs or [],
            recovery_action=recovery_action, contract_help=contract_help,
        )
        self.details = self.report


def require(condition, code, message, **details):
    if not condition:
        fields = {"stage", "retryability", "bound_inputs", "partial_artifact_refs", "recovery_action", "contract_help"}
        typed = {k: v for k, v in details.items() if k in fields}
        extra = {k: v for k, v in details.items() if k not in fields}
        if extra:
            typed["bound_inputs"] = {**(typed.get("bound_inputs") or {}), **extra}
        raise ProtocolError(code, message, **typed)
