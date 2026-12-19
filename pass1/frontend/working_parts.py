"""Source-video expectations shared by RGB input validation and reference authoring."""

ROLES = ('working_surface','load_bearing','working_and_load_bearing','incidental')
BEHAVIORS = ('rigid','relative_motion','contact_deformation','unknown')

def source_expectations(value, entities):
    """Validate material requirements against the named RGB entities."""
    if not isinstance(value, dict) or set(value) - set(entities):
        raise ValueError('expected working parts must name source entities')
    for entity, parts in value.items():
        if not isinstance(parts, list) or not parts:
            raise ValueError('expected working parts need a list of source-backed parts')
        names = set()
        for part in parts:
            if isinstance(part,dict) and part.get('role') not in ROLES:
                raise ValueError(f'{entity}: working part role {part.get("role")!r}; choose '+', '.join(ROLES))
            if isinstance(part,dict) and part.get('behavior') not in BEHAVIORS:
                raise ValueError(f'{entity}: working part behavior {part.get("behavior")!r}; choose '+', '.join(BEHAVIORS))
            if (not isinstance(part, dict) or
                    set(part) - {'part', 'role', 'behavior', 'source_basis', 'requires_rebound'} or
                    not all(isinstance(part.get(k), str) and part[k].strip() for k in ('part', 'source_basis')) or
                    part['part'] in names or
                    type(part.get('requires_rebound', False)) is not bool):
                raise ValueError(f'{entity}: invalid source-backed working part requirement')
            names.add(part['part'])
    return value
