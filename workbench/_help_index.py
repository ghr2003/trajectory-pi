"""Read-only, capability-aware OS-style help catalog for ``WorkbenchContext.help()``.

Design invariants:
- Pure read-only: never mutates ``ctx``, ``ctx.data``, ledger, workspace, or ``_KinUsageProxy`` access counters.
- Zero arbitrary filesystem joins: user queries look up only pre-indexed trusted relative paths/symbols/aliases.
- Live API truth: extracts public signatures from unwrapped loaded classes (never ``getattr(ctx.kin, ...)``)
  and separates verified real API ``symbols`` from error-correction ``aliases``.
- Zero regex execution on untrusted query text; deterministic ordering and UTF-8 byte-bounded listings.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping
import weakref

_DOCS_ROOT = Path(__file__).resolve().parent / 'docs'
_MAX_QUERY_CHARS = 160
_MAX_ROOT_BYTES = 2400
_MAX_SEARCH_BYTES = 1600
_MAX_NOTE_BYTES = 8192
_MAX_SEARCH_HITS = 8
_MAX_SUGGESTIONS = 4


@dataclass(frozen=True)
class _HelpSection:
    doc_path: str
    section_id: str
    heading: str
    summary: str
    symbols: tuple[str, ...]
    aliases: tuple[str, ...]
    fix_hint: str
    requires: tuple[str, ...]
    body: str
    utf8_bytes: int
    lines: int


@dataclass(frozen=True)
class _HelpDoc:
    path: str
    directory: str
    title: str
    summary: str
    symbols: tuple[str, ...]
    aliases: tuple[str, ...]
    fix_hint: str
    requires: tuple[str, ...]
    body: str
    sections: tuple[_HelpSection, ...]
    utf8_bytes: int
    lines: int


@dataclass(frozen=True)
class _HelpCatalog:
    docs_by_path: Mapping[str, _HelpDoc]
    dirs: Mapping[str, tuple[str, ...]]
    sections_by_id: Mapping[str, _HelpSection]


_CATALOG_CACHE: dict[str, _HelpCatalog] = {}
_CLASS_SIG_CACHE: weakref.WeakKeyDictionary[type, Mapping[str, str]] = weakref.WeakKeyDictionary()


def _split_csv(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in str(raw or '').split(',') if item.strip())


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    text = raw_text.replace('\r\n', '\n')
    if not text.startswith('---\n'):
        return {}, text
    end_pos = text.find('\n---\n', 4)
    if end_pos < 0:
        return {}, text
    header_block = text[4:end_pos]
    body = text[end_pos + 5:].lstrip('\n')
    meta: dict[str, str] = {}
    for line in header_block.splitlines():
        s = line.strip()
        if not s or s.startswith('#') or ':' not in s:
            continue
        k, v = s.split(':', 1)
        meta[k.strip().lower()] = v.strip()
    return meta, body


def _parse_section_meta_comment(line: str) -> dict[str, str]:
    s = line.strip()
    if not (s.startswith('<!--') and s.endswith('-->')):
        return {}
    inner = s[4:-3].strip()
    out: dict[str, str] = {}
    for part in inner.split('|'):
        seg = part.strip()
        if ':' not in seg:
            continue
        k, v = seg.split(':', 1)
        out[k.strip().lower()] = v.strip()
    return out


def _parse_sections(doc_path: str, doc_requires: tuple[str, ...], body: str) -> tuple[_HelpSection, ...]:
    lines = body.splitlines()
    starts: list[tuple[int, str]] = []
    for i, ln in enumerate(lines):
        if ln.startswith('## '):
            starts.append((i, ln[3:].strip()))
    if not starts:
        return ()
    sections: list[_HelpSection] = []
    for idx_pos, (start_i, heading) in enumerate(starts):
        end_i = starts[idx_pos + 1][0] if idx_pos + 1 < len(starts) else len(lines)
        chunk = lines[start_i:end_i]
        sec_meta: dict[str, str] = {}
        body_lines = list(chunk)
        if len(body_lines) >= 2:
            parsed = _parse_section_meta_comment(body_lines[1])
            if parsed:
                sec_meta = parsed
                del body_lines[1]
        sec_body = '\n'.join(body_lines).strip()
        slug = sec_meta.get('id') or heading.strip().split()[0].strip('`()')
        sec_id = f'{doc_path}#{slug}'
        syms = _split_csv(sec_meta.get('symbols', ''))
        if not syms and slug and slug.replace('.', '').replace('_', '').isalnum():
            syms = (slug,)
        aliases = _split_csv(sec_meta.get('aliases', ''))
        req = _split_csv(sec_meta.get('requires', '')) or doc_requires
        summary = sec_meta.get('summary', '')
        if not summary:
            for bl in body_lines[1:]:
                bs = bl.strip()
                if bs and not bs.startswith('```'):
                    summary = bs[:120]
                    break
        sec_bytes = len(sec_body.encode('utf-8'))
        sections.append(
            _HelpSection(
                doc_path=doc_path,
                section_id=sec_id,
                heading=heading,
                summary=summary,
                symbols=syms,
                aliases=aliases,
                fix_hint=sec_meta.get('fix', ''),
                requires=req,
                body=sec_body,
                utf8_bytes=sec_bytes,
                lines=len(sec_body.splitlines()),
            )
        )
    return tuple(sections)


def _load_catalog(docs_root: Path = _DOCS_ROOT) -> _HelpCatalog:
    key = str(docs_root.resolve())
    cached = _CATALOG_CACHE.get(key)
    if cached is not None:
        return cached
    docs_by_path: dict[str, _HelpDoc] = {}
    dirs_map: dict[str, list[str]] = {}
    sections_by_id: dict[str, _HelpSection] = {}
    if docs_root.is_dir():
        for md_file in sorted(docs_root.rglob('*.md')):
            if md_file.is_symlink() or not md_file.is_file():
                continue
            rel = md_file.relative_to(docs_root).as_posix()
            if not rel.endswith('.md'):
                continue
            doc_path = rel[:-3]
            directory = doc_path.split('/', 1)[0] if '/' in doc_path else 'root'
            raw = md_file.read_text(encoding='utf-8')
            meta, body = _parse_frontmatter(raw)
            body_clean = '\n'.join(
                ln for ln in body.strip().splitlines()
                if not _parse_section_meta_comment(ln)
            ).strip()
            reqs = _split_csv(meta.get('requires', 'any')) or ('any',)
            sections = _parse_sections(doc_path, reqs, body.strip())
            doc = _HelpDoc(
                path=doc_path,
                directory=directory,
                title=meta.get('title') or doc_path,
                summary=meta.get('summary') or '',
                symbols=_split_csv(meta.get('symbols', '')),
                aliases=_split_csv(meta.get('aliases', '')),
                fix_hint=meta.get('fix', ''),
                requires=reqs,
                body=body_clean,
                sections=sections,
                utf8_bytes=len(body_clean.encode('utf-8')),
                lines=len(body_clean.splitlines()),
            )
            docs_by_path[doc_path] = doc
            dirs_map.setdefault(directory, []).append(doc_path)
            for sec in sections:
                sections_by_id[sec.section_id] = sec
    catalog = _HelpCatalog(
        docs_by_path=docs_by_path,
        dirs={d: tuple(sorted(ps)) for d, ps in sorted(dirs_map.items())},
        sections_by_id=sections_by_id,
    )
    _CATALOG_CACHE[key] = catalog
    return catalog


def _class_public_signatures(cls: type) -> Mapping[str, str]:
    cached = _CLASS_SIG_CACHE.get(cls)
    if cached is not None:
        return cached
    sigs: dict[str, str] = {}
    for name in sorted(dir(cls)):
        if name.startswith('_'):
            continue
        try:
            raw_attr = inspect.getattr_static(cls, name)
        except AttributeError:
            continue
        if isinstance(raw_attr, property):
            sigs[name] = f'{name} (property)'
            continue
        is_static = isinstance(raw_attr, staticmethod)
        is_cls = isinstance(raw_attr, classmethod)
        fn = raw_attr.__func__ if (is_static or is_cls) else raw_attr
        if callable(fn):
            try:
                sig_obj = inspect.signature(fn)
                params = list(sig_obj.parameters.values())
                if not is_static and params:
                    first = params[0]
                    if (is_cls and first.name == 'cls') or (not is_cls and first.name == 'self'):
                        sig_obj = sig_obj.replace(parameters=params[1:])
                sig = str(sig_obj)
            except (TypeError, ValueError):
                sig = '(...)'
            sigs[name] = f'{name}{sig}'
    frozen = MappingProxyType(sigs)
    try:
        _CLASS_SIG_CACHE[cls] = frozen
    except TypeError:
        pass
    return frozen


def _unwrap_kin_class(ctx: Any) -> type:
    """Resolve the live ``KinematicsWorkbenchAPI`` class WITHOUT calling ``getattr(ctx.kin, ...)``."""
    ctx_dict = getattr(ctx, '__dict__', None)
    raw_kin = ctx_dict.get('_kin') if isinstance(ctx_dict, dict) else None
    if raw_kin is not None:
        try:
            target = object.__getattribute__(raw_kin, '_target')
        except AttributeError:
            target = raw_kin
        return type(target)
    from .kin_api import KinematicsWorkbenchAPI
    return KinematicsWorkbenchAPI


def _detect_capabilities(ctx: Any) -> dict[str, Any]:
    """Inspect live capabilities on ``ctx`` with zero side effects or proxy metering."""
    ctx_dict = getattr(ctx, '__dict__', None)
    inst = ctx_dict if isinstance(ctx_dict, dict) else {}
    has_read_rgb = callable(inst.get('read_rgb'))
    has_render_sim = callable(inst.get('render_sim'))
    research_mode = bool(has_read_rgb or has_render_sim or inst.get('_research_mode'))
    goal_acc = inst.get('_goal_accessor')
    has_goal_adapter = bool(goal_acc is not None and getattr(goal_acc, '_adapter', None) is not None)
    kin_cls = _unwrap_kin_class(ctx)
    kin_sigs = _class_public_signatures(kin_cls)
    ws = inst.get('workspace')
    offer_keys: tuple[str, ...] = ()
    if ws is not None and callable(getattr(ws, 'keys', None)):
        try:
            offer_keys = tuple(sorted(str(k) for k in ws.keys('research_offer/')))
        except Exception:
            offer_keys = ()
    return {
        'research_mode': research_mode,
        'pass2_available': not research_mode,
        'has_goal_adapter': has_goal_adapter,
        'bare_context': goal_acc is None and not research_mode,
        'has_read_rgb': has_read_rgb,
        'has_render_sim': has_render_sim,
        'kin_cls': kin_cls,
        'kin_sigs': kin_sigs,
        'offer_keys': offer_keys,
        'ws': ws,
    }


def _requirement_met(reqs: tuple[str, ...], caps: Mapping[str, Any]) -> bool:
    for r in reqs:
        if r in ('', 'any'):
            continue
        if r in ('pass2_goal', 'pass2_commit', 'pass2_only'):
            if not caps['pass2_available']:
                return False
        elif r == 'research_lab':
            if not caps['research_mode']:
                return False
        elif r == 'read_rgb':
            if not caps['has_read_rgb']:
                return False
        elif r == 'render_sim':
            if not caps['has_render_sim']:
                return False
        elif r.startswith('kin_method:'):
            mname = r.split(':', 1)[1].strip()
            if mname not in caps['kin_sigs']:
                return False
    return True


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode('utf-8')
    if len(raw) <= max_bytes:
        return text
    suffix = '\n... (truncated; query a specific path or symbol)'
    budget = max(64, max_bytes - len(suffix.encode('utf-8')))
    clipped = raw[:budget].decode('utf-8', errors='ignore').rstrip()
    return clipped + suffix


def _validate_query(raw: str) -> tuple[str | None, str | None]:
    q = str(raw).strip()
    if len(q) > _MAX_QUERY_CHARS:
        return None, f'Query too long ({len(q)} chars; max {_MAX_QUERY_CHARS}). Use a short path or symbol.'
    if any((ord(ch) < 32 or 0x7F <= ord(ch) <= 0x9F) for ch in q):
        return None, 'Invalid help query: control characters are not allowed.'
    if '\\' in q or '..' in q:
        return None, f'Invalid help path {q!r}: relative traversal is not allowed. Try ctx.help().'
    return q.lstrip('/'), None


def _render_root(catalog: _HelpCatalog, caps: Mapping[str, Any]) -> str:
    mode_label = 'Research Lab Surface' if caps['research_mode'] else 'White-box Pass-2 Surface'
    dir_descs = {
        'core': 'Core primitives: row, eval, state, intent, diagnose, vision, workspace'
        + (', lab_submit' if caps['research_mode'] else ', goal, commit'),
        'edit': 'Immutable Candidate edits (edit_window, blend_window, translate, rotate, add_joints, set_joints) & ctx.math',
        'kin': f'White-box kinematics on ctx.kin ({len(caps["kin_sigs"])} live members)',
        'troubleshoot': 'Common API errors, sandbox rules, and quick fixes',
    }
    lines = [
        f'WorkbenchContext ({mode_label})',
        '  Usage: print(ctx.help("<dir>/")) | print(ctx.help("<path>")) | print(ctx.help("<symbol>")) | print(ctx.help(search="<term>"))',
        '  Attributes: model, data, meta, workspace, goal, math, kin',
        '  Core ops: base, from_dense, eval_native, load_batch, diagnose, snapshot_state, set_state, contact_frame, history, intent, show, watch',
        '  Directories:',
    ]
    for dname in ('core', 'edit', 'kin', 'troubleshoot'):
        avail = [
            p for p in catalog.dirs.get(dname, ())
            if _requirement_met(catalog.docs_by_path[p].requires, caps)
        ]
        if not avail:
            continue
        total_b = sum(catalog.docs_by_path[p].utf8_bytes for p in avail)
        lines.append(f'    {dname + "/":<15s} {dir_descs.get(dname, "")} ({len(avail)} pages, {total_b} B)')
    if caps['offer_keys']:
        lines.append(f'    {"notes/":<15s} Read-only research offers in ctx.workspace [unverified] ({len(caps["offer_keys"])} entries)')
    lines.append('  Quick lookups: ctx.help("kin/"), ctx.help("core/row"), ctx.help("core/workspace"), ctx.help(search="candidate_id")')
    if caps['research_mode']:
        lines.append('  Lab extras: ctx.read_rgb(t_s), ctx.render_sim(...), lab.submit(...) -> see ctx.help("core/vision"), ctx.help("core/lab_submit")')
    else:
        lines.append('  Legacy topics: ctx.help("kin"), ctx.help("edit"), ctx.help("goal"), ctx.help("commit")')
    return _truncate_utf8('\n'.join(lines), _MAX_ROOT_BYTES)


def _kin_method_sections(catalog: _HelpCatalog, caps: Mapping[str, Any]) -> dict[str, _HelpSection]:
    out: dict[str, _HelpSection] = {}
    kin_doc = catalog.docs_by_path.get('kin/api')
    if kin_doc is not None:
        for sec in kin_doc.sections:
            mname = sec.heading.strip().split()[0].strip('`()')
            if mname in caps['kin_sigs'] and _requirement_met(sec.requires, caps):
                out[mname] = sec
    return out


def _render_kin_dir(catalog: _HelpCatalog, caps: Mapping[str, Any]) -> str:
    sec_map = _kin_method_sections(catalog, caps)
    kin_cls = caps['kin_cls']
    lines = [
        f'kin/ ({len(caps["kin_sigs"])} live members on {kin_cls.__name__})',
        '  Read one member: print(ctx.help("kin/<name>")) or print(ctx.help("<name>"))',
        '  Full compact sheet: print(ctx.help("kin"))',
    ]
    for mname, live_sig in sorted(caps['kin_sigs'].items()):
        sec = sec_map.get(mname)
        if sec is not None:
            lines.append(f'  kin/{mname:<26s} {sec.summary} ({sec.utf8_bytes} B)')
        else:
            raw_attr = inspect.getattr_static(kin_cls, mname, None)
            doc_first = ''
            raw_doc = getattr(raw_attr, '__doc__', None) or ''
            if raw_doc.strip():
                doc_first = raw_doc.strip().splitlines()[0].strip()
            desc = doc_first or live_sig
            lines.append(f'  kin/{mname:<26s} {desc} [live signature]')
    for p in catalog.dirs.get('kin', ()):
        if p == 'kin/api':
            continue
        doc = catalog.docs_by_path[p]
        if _requirement_met(doc.requires, caps):
            lines.append(f'  {p:<30s} {doc.summary} ({doc.utf8_bytes} B)')
    return '\n'.join(lines)


def _render_kin_member(mname: str, catalog: _HelpCatalog, caps: Mapping[str, Any]) -> str | None:
    if mname not in caps['kin_sigs']:
        return None
    live_sig = caps['kin_sigs'][mname]
    sec_map = _kin_method_sections(catalog, caps)
    sec = sec_map.get(mname)
    if sec is not None:
        return f'Path: kin/{mname}\nLive signature: ctx.kin.{live_sig}\n\n{sec.body}'
    kin_cls = caps['kin_cls']
    raw_attr = inspect.getattr_static(kin_cls, mname, None)
    raw_doc = (getattr(raw_attr, '__doc__', None) or '').strip()
    body = raw_doc if raw_doc else 'No separate markdown section; signature extracted from live class.'
    return f'Path: kin/{mname}\nLive signature: ctx.kin.{live_sig}\n\n{body}'


def _render_kin_legacy(catalog: _HelpCatalog, caps: Mapping[str, Any]) -> str:
    sec_map = _kin_method_sections(catalog, caps)
    kin_cls = caps['kin_cls']
    lines = [
        f'Kinematics API (ctx.kin) — {len(caps["kin_sigs"])} live members on {kin_cls.__name__}:',
        '  Detailed section for one member: print(ctx.help("kin/<name>")) or print(ctx.help("<name>"))',
    ]
    for mname, live_sig in sorted(caps['kin_sigs'].items()):
        sec = sec_map.get(mname)
        desc = sec.summary if sec is not None else ''
        if not desc:
            raw_attr = inspect.getattr_static(kin_cls, mname, None)
            raw_doc = (getattr(raw_attr, '__doc__', None) or '').strip()
            desc = raw_doc.splitlines()[0].strip() if raw_doc else ''
        lines.append(f'  ctx.kin.{live_sig}')
        if desc:
            lines.append(f'    {desc}')
    lines.extend([
        '  Example (inspect clearance + preload sweep):',
        '    print(ctx.kin.clearance_map(obj_name, side="left", t=t_fail, ref=row))',
        '    outs = [ctx.kin.align_and_preload(c0, obj_name, active_chains, (t_a, t_b), preload_n=f) for f in (1.5, 3.0, 5.0)]',
        '    br = ctx.eval_native(outs, window_s=(t0, t1), stop_on_failure=True)',
    ])
    return '\n'.join(lines)


def _render_dir(dir_name: str, catalog: _HelpCatalog, caps: Mapping[str, Any]) -> str:
    if dir_name == 'kin':
        return _render_kin_dir(catalog, caps)
    if dir_name == 'notes':
        offers = caps['offer_keys']
        if not offers:
            return 'notes/: No read-only research offers are currently mounted in ctx.workspace.'
        lines = [
            f'notes/ ({len(offers)} read-only research offers in ctx.workspace; source=research_offer, unverified):',
            '  Read one entry: print(ctx.help("notes/<key>")) or ctx.workspace.get("<key>")',
        ]
        for ok in offers[:20]:
            lines.append(f'  notes/{ok}')
        if len(offers) > 20:
            lines.append(f'  ... (+{len(offers) - 20} more)')
        return '\n'.join(lines)
    paths = catalog.dirs.get(dir_name, ())
    avail = [catalog.docs_by_path[p] for p in paths if _requirement_met(catalog.docs_by_path[p].requires, caps)]
    if not avail:
        return f'Unknown or unavailable help directory {(dir_name + "/")!r}. Run print(ctx.help()) to list directories.'
    lines = [f'{dir_name}/ ({len(avail)} pages):']
    for doc in avail:
        lines.append(f'  {doc.path:<22s} {doc.summary} ({doc.lines} lines, {doc.utf8_bytes} B)')
    lines.append(f'  Read a page: print(ctx.help("{avail[0].path}"))')
    return '\n'.join(lines)


def _render_doc(doc: _HelpDoc, caps: Mapping[str, Any]) -> str:
    body = doc.body
    hidden_secs = [sec for sec in doc.sections if not _requirement_met(sec.requires, caps)]
    if hidden_secs:
        for sec in hidden_secs:
            body = body.replace(sec.body, '')
        body = '\n'.join(ln for ln in body.splitlines()).strip()
    parts = [f'Path: {doc.path} ({doc.lines} lines, {doc.utf8_bytes} B)', body]
    if doc.path == 'core/goal' and not caps['has_goal_adapter'] and not caps['bare_context']:
        parts.insert(1, '[Note: no GoalAdapter is registered on this context; status() is read-only.]')
    if doc.path == 'core/vision' and (caps['has_read_rgb'] or caps['has_render_sim']):
        extra = ['\n## Research Lab Vision Extras']
        if caps['has_read_rgb']:
            extra.append('- `ctx.read_rgb(t_s)` -> native RGB `(H, W, 3)` uint8 plus `K`, `T_world_camera`, `T_camera_world`, `source_pts_s`, `frame_index`.')
        if caps['has_render_sim']:
            extra.append(
                '- `ctx.render_sim(ref=None, t_s=0.0, *, lookat=None, distance=None, azimuth=None, elevation=None, '
                'fovy=None, cam_pose=None, K=None, width=640, height=480, collision=False, headlight_gain=None, '
                'brightness_gain=None, staged=False, source_size_wh=None)` -> isolated offscreen RGB render.'
            )
        parts.append('\n'.join(extra))
    return '\n\n'.join(parts)


def _render_note_entry(subpath: str, caps: Mapping[str, Any]) -> str:
    ws = caps.get('ws')
    offers = set(caps.get('offer_keys') or ())
    key = subpath if subpath in offers else (f'research_offer/{subpath}' if f'research_offer/{subpath}' in offers else None)
    if key is None or ws is None or not callable(getattr(ws, 'get', None)):
        return f'No read-only research offer matched {subpath!r}. Run print(ctx.help("notes/")) to list mounted offers.'
    try:
        val = ws.get(key)
    except Exception as exc:
        return f'Unable to read research offer {key!r} ({type(exc).__name__}: {exc}).'
    if isinstance(val, Mapping) and 'content' in val:
        hdr = f'Path: notes/{key}\nSource: research_offer (read-only, unverified)\nRel: {val.get("rel_path", key)} | lab_only={val.get("lab_only", False)}'
        return _truncate_utf8(f'{hdr}\n\n{str(val.get("content", ""))}', _MAX_NOTE_BYTES)
    return _truncate_utf8(f'Path: notes/{key}\nSource: research_offer (read-only, unverified)\n\n{val!r}', _MAX_NOTE_BYTES)


def _collect_search_hits(query: str, catalog: _HelpCatalog, caps: Mapping[str, Any]) -> list[tuple[int, str, str, str]]:
    """Return sorted ``(tier, canonical_path, display_line, kind)`` hits with deterministic ordering."""
    ql = query.lower()
    best_by_key: dict[str, tuple[int, str, str, str]] = {}

    def _record(tier: int, key: str, line: str, kind: str) -> None:
        prev = best_by_key.get(key)
        if prev is None or tier < prev[0]:
            best_by_key[key] = (tier, key, line, kind)

    for doc in catalog.docs_by_path.values():
        if not _requirement_met(doc.requires, caps):
            continue
        hint = doc.fix_hint or doc.summary or doc.title
        line = f'{doc.path:<18s} {hint}'
        path_l = doc.path.lower()
        syms_l = [s.lower() for s in doc.symbols]
        aliases_l = [a.lower() for a in doc.aliases]
        if ql == path_l or ql in syms_l:
            _record(1, doc.path, line, 'doc')
        elif ql in aliases_l:
            _record(2, doc.path, line, 'doc')
        elif any(s.startswith(ql) for s in syms_l) or any(a.startswith(ql) for a in aliases_l) or path_l.startswith(ql):
            _record(3, doc.path, line, 'doc')
        elif (
            ql in path_l
            or ql in doc.title.lower()
            or ql in doc.summary.lower()
            or ql in doc.fix_hint.lower()
            or any(ql in s for s in syms_l)
            or any(ql in a for a in aliases_l)
        ):
            _record(4, doc.path, line, 'doc')

        for sec in doc.sections:
            if not _requirement_met(sec.requires, caps):
                continue
            s_hint = sec.fix_hint or sec.summary or sec.heading
            disp_path = f'kin/{sec.heading.split()[0]}' if doc.path == 'kin/api' else sec.section_id
            s_line = f'{disp_path:<18s} {s_hint}'
            s_syms = [s.lower() for s in sec.symbols]
            s_aliases = [a.lower() for a in sec.aliases]
            if ql == disp_path.lower() or ql in s_syms:
                _record(1, disp_path, s_line, 'section')
            elif ql in s_aliases:
                _record(2, disp_path, s_line, 'section')
            elif any(s.startswith(ql) for s in s_syms) or any(a.startswith(ql) for a in s_aliases):
                _record(3, disp_path, s_line, 'section')
            elif ql in sec.heading.lower() or ql in sec.summary.lower() or ql in sec.fix_hint.lower():
                _record(4, disp_path, s_line, 'section')

    # Live kin methods not documented in kin/api.md (e.g., isolated W1 additions)
    documented_kin = set(_kin_method_sections(catalog, caps).keys())
    for mname, live_sig in sorted(caps['kin_sigs'].items()):
        if mname in documented_kin:
            continue
        ml = mname.lower()
        kpath = f'kin/{mname}'
        kline = f'{kpath:<18s} Live signature: ctx.kin.{live_sig}'
        if ql == ml or ql == kpath.lower() or ql == f'ctx.kin.{ml}':
            _record(1, kpath, kline, 'live_kin')
        elif ml.startswith(ql):
            _record(3, kpath, kline, 'live_kin')
        elif ql in ml:
            _record(4, kpath, kline, 'live_kin')

    # Optional read-only /notes/ research offers strictly AFTER API facts (tier 5)
    for ok in caps.get('offer_keys') or ():
        if ql in ok.lower():
            npath = f'notes/{ok}'
            _record(5, npath, f'{npath:<18s} [research_offer:unverified] Read via ctx.help("{npath}")', 'note')

    hits = sorted(best_by_key.values(), key=lambda x: (x[0], x[1]))
    return hits


def _render_search(query: str, catalog: _HelpCatalog, caps: Mapping[str, Any]) -> str:
    hits = _collect_search_hits(query, catalog, caps)
    if not hits:
        return f'No help entry matched {query!r}. Run print(ctx.help()) to view top-level directories.'
    shown = hits[:_MAX_SEARCH_HITS]
    lines = [h[2] for h in shown]
    if len(hits) > _MAX_SEARCH_HITS:
        lines.append(f'... (+{len(hits) - _MAX_SEARCH_HITS} more matches; refine search term)')
    return _truncate_utf8('\n'.join(lines), _MAX_SEARCH_BYTES)


def _render_section_target(target_key: str, catalog: _HelpCatalog, caps: Mapping[str, Any]) -> str | None:
    if target_key.startswith('kin/'):
        mname = target_key.split('/', 1)[1]
        res = _render_kin_member(mname, catalog, caps)
        if res is not None:
            return res
    if target_key in catalog.docs_by_path:
        doc = catalog.docs_by_path[target_key]
        if _requirement_met(doc.requires, caps):
            return _render_doc(doc, caps)
    if target_key in catalog.sections_by_id:
        sec = catalog.sections_by_id[target_key]
        if _requirement_met(sec.requires, caps):
            hdr = f'Path: {sec.doc_path} ({sec.section_id})'
            if sec.fix_hint:
                hdr += f'\nFix: {sec.fix_hint}'
            return f'{hdr}\n\n{sec.body}'
    return None


def _render_not_found(query: str, catalog: _HelpCatalog, caps: Mapping[str, Any]) -> str:
    tokens = [tok for tok in query.lower().replace('.', ' ').replace('/', ' ').replace('_', ' ').split() if len(tok) >= 3]
    cand_paths: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        for _, key, _, _ in _collect_search_hits(tok, catalog, caps):
            if key not in seen:
                seen.add(key)
                cand_paths.append(key)
            if len(cand_paths) >= _MAX_SUGGESTIONS:
                break
        if len(cand_paths) >= _MAX_SUGGESTIONS:
            break
    if cand_paths:
        sugg = ', '.join(f'"{p}"' for p in cand_paths)
        return (
            f'No help topic matched {query!r}. Closest entries: {sugg}.\n'
            'Run print(ctx.help()) for directories or print(ctx.help(search="...")) to search.'
        )
    return (
        f'No help topic matched {query!r}.\n'
        'Run print(ctx.help()) for top-level directories or print(ctx.help(search="...")) to search.'
    )


def render_help(ctx: Any, topic: str | None = None, *, search: str | None = None) -> str:
    """Render concise, capability-aware, read-only Workbench help text."""
    catalog = _load_catalog()
    caps = _detect_capabilities(ctx)

    if search is not None:
        clean_s, err_s = _validate_query(search)
        if err_s is not None:
            return err_s
        if not clean_s:
            return _render_root(catalog, caps)
        return _render_search(clean_s, catalog, caps)

    if topic is None or not str(topic).strip():
        return _render_root(catalog, caps)

    clean_q, err_q = _validate_query(topic)
    if err_q is not None:
        return err_q
    if not clean_q:
        return _render_root(catalog, caps)

    # 1) Directory listing (explicit trailing '/')
    if clean_q.endswith('/'):
        return _render_dir(clean_q[:-1].lower(), catalog, caps)

    ql = clean_q.lower()

    # 2) Read-only /notes/<key> lookup
    if ql == 'notes':
        return _render_dir('notes', catalog, caps)
    if ql.startswith('notes/'):
        return _render_note_entry(clean_q.split('/', 1)[1], caps)

    # 3) Backward-compatible legacy short topics
    if ql == 'kin':
        return _render_kin_legacy(catalog, caps)
    if ql == 'edit':
        edit_doc = catalog.docs_by_path.get('edit/candidate')
        if edit_doc is not None and _requirement_met(edit_doc.requires, caps):
            return _render_doc(edit_doc, caps)
        return 'Help page "edit/candidate" is not available in this catalog. Run print(ctx.help()).'
    if ql == 'goal':
        if not caps['pass2_available']:
            return (
                'Pass-2 Goal ledger (ctx.goal.update_*) is not available in this research lab context.\n'
                'Use print(ctx.help("core/lab_submit")) for research lab delivery via lab.submit(...).'
            )
        goal_doc = catalog.docs_by_path.get('core/goal')
        if goal_doc is not None:
            return _render_doc(goal_doc, caps)
        return 'Help page "core/goal" is not available in this catalog. Run print(ctx.help()).'
    if ql == 'commit':
        if not caps['pass2_available']:
            return (
                'Pass-2 commit/rewind/finish tools are not available in this research lab context.\n'
                'Use print(ctx.help("core/lab_submit")) for research lab delivery via lab.submit(...).'
            )
        commit_doc = catalog.docs_by_path.get('core/commit')
        if commit_doc is not None:
            return _render_doc(commit_doc, caps)
        return 'Help page "core/commit" is not available in this catalog. Run print(ctx.help()).'
    legacy_core = {
        'row': 'core/row',
        'eval': 'core/eval',
        'state': 'core/state',
        'intent': 'core/intent',
        'diagnose': 'core/diagnose',
        'vision': 'core/vision',
        'workspace': 'core/workspace',
        'overview': 'core/overview',
        'errors': 'troubleshoot/errors',
        'troubleshoot': 'troubleshoot/errors',
        'lab_submit': 'core/lab_submit',
    }
    if ql in legacy_core:
        target_p = legacy_core[ql]
        if target_p in catalog.docs_by_path and _requirement_met(catalog.docs_by_path[target_p].requires, caps):
            return _render_doc(catalog.docs_by_path[target_p], caps)

    # 4) Exact canonical doc path, section path, or kin/<member>
    if clean_q in catalog.docs_by_path:
        doc = catalog.docs_by_path[clean_q]
        if _requirement_met(doc.requires, caps):
            return _render_doc(doc, caps)
        return f'Help page {clean_q!r} is not available in this runtime environment. Run print(ctx.help()).'
    if clean_q in catalog.sections_by_id:
        sec_out = _render_section_target(clean_q, catalog, caps)
        if sec_out is not None:
            return sec_out
    if ql.startswith('kin/'):
        mname = clean_q.split('/', 1)[1]
        kin_out = _render_kin_member(mname, catalog, caps)
        if kin_out is not None:
            return kin_out
        return f'No live ctx.kin member named {mname!r}. Run print(ctx.help("kin/")) to list live members.'
    if ql in ('core', 'troubleshoot'):
        return _render_dir(ql, catalog, caps)

    # 5) Direct symbol or alias lookup (exact tier 1 or tier 2)
    hits = _collect_search_hits(clean_q, catalog, caps)
    exact_sym = [h for h in hits if h[0] == 1]
    if len(exact_sym) == 1:
        rendered = _render_section_target(exact_sym[0][1], catalog, caps)
        if rendered is not None:
            return rendered
    if len(exact_sym) > 1:
        return _truncate_utf8(
            '\n'.join([f'Multiple exact matches for {clean_q!r} (specify a path):'] + [h[2] for h in exact_sym[:_MAX_SEARCH_HITS]]),
            _MAX_SEARCH_BYTES,
        )

    exact_alias = [h for h in hits if h[0] == 2]
    if len(exact_alias) == 1:
        rendered = _render_section_target(exact_alias[0][1], catalog, caps)
        if rendered is not None:
            return rendered
    if len(exact_alias) > 1:
        return _truncate_utf8(
            '\n'.join(h[2] for h in exact_alias[:_MAX_SEARCH_HITS]),
            _MAX_SEARCH_BYTES,
        )

    # 6) Focused miss with up to a few closest entries (NEVER dump full manual!)
    return _render_not_found(clean_q, catalog, caps)


__all__ = ['render_help']
