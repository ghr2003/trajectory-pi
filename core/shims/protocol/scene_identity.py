"""Read expected native Scene identity without importing NumPy or a simulator."""
import ast
import hashlib
import json
from pathlib import Path
import re
import zipfile


def _require(value, message):
    if not value:
        raise ValueError("binding_mismatch: " + message)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def _checked(ref, base):
    _require(isinstance(ref, dict) and isinstance(ref.get("path"), str) and re.fullmatch("[0-9a-f]{64}", ref.get("sha256", "")), "path/hash reference required")
    path = (Path(base) / ref["path"]).resolve()
    _require(path.is_file() and _sha(path) == ref["sha256"], "file identity changed: " + str(path))
    return path


def scalar_string(npz_path, name):
    with zipfile.ZipFile(npz_path) as z:
        raw = z.read(z.getinfo(name + ".npy"))
    _require(len(raw) >= 10 and raw[:6] == b"\x93NUMPY" and raw[6] in (1, 2, 3), "unsupported NPY header")
    off = 8 + (2 if raw[6] == 1 else 4)
    length = int.from_bytes(raw[8:off], "little")
    header = ast.literal_eval(raw[off:off + length].decode("utf8" if raw[6] == 3 else "latin1"))
    _require(header["shape"] in ((), (1,)), "expected scalar metadata")
    m = re.fullmatch(r"([<>=|])([US])(\d+)", header["descr"])
    _require(m is not None, "expected string metadata")
    order, kind, width = m.group(1), m.group(2), int(m.group(3))
    enc = "utf8" if kind == "S" else "utf-32-le" if order == "<" else "utf-32-be"
    val = raw[off + length:off + length + width * (4 if kind == "U" else 1)].decode(enc).rstrip("\0")
    _require(re.fullmatch("[0-9a-f]{64}", val) is not None, "invalid saved binding identity")
    return val


def resolve_request_identity(request_path, sim_library_root):
    request_path = Path(request_path).resolve()
    bundle_path = _checked(_read(request_path)["bundle"], request_path.parent)
    bundle = _read(bundle_path)
    _require(bundle.get("schema") == "reference_bundle.v1" and bundle.get("status") == "prepared", "prepared ReferenceBundle required")
    arts = bundle["artifacts"]
    clip_path, config_path, ref_path = _checked(arts["clip"], bundle_path.parent), _checked(arts["config"], bundle_path.parent), _checked(arts["reference"], bundle_path.parent)
    clip, native_binding = _read(clip_path), scalar_string(ref_path, "binding_identity")
    lib = Path(sim_library_root).resolve()
    if (lib / "library").is_dir():
        lib = lib / "library"
    elif not (lib / "bimanual.py").is_file() and (lib.parent / "core/sim/bimanual.py").is_file():
        lib = lib.parent / "core/sim"
    inputs = dict(clip=_sha(clip_path), trajectory=clip["trajectory_sha256"], config=_sha(config_path), reference=_sha(ref_path), model=native_binding,
                  runner=_sha(lib / "bimanual.py"), binding_code=_sha(lib / "model.py"), observation_code=_sha(lib / "observations.py"),
                  clock_code=_sha(lib / "bimanual_clock.py"), command_code=_sha(lib / "command_plan.py"))
    config = _read(config_path)
    if "coupling_contract" in config:
        cp = _checked(config["coupling_contract"], config_path.parent)
        _checked(_read(cp)["arrays"], cp.parent)
        inputs["coupling_contract"] = config["coupling_contract"]["sha256"]
    reset = _read(_checked(config["formal_reset"], config_path.parent))
    _require(reset["compiled_model_sha256"] == bundle["compiled_model_sha256"], "formal reset model differs")
    _checked(reset["arrays"], _checked(config["formal_reset"], config_path.parent).parent)
    inputs["formal_reset"] = config["formal_reset"]["sha256"]
    inputs["formal_reset_state"] = reset["state_sha256"]
    ident = hashlib.sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(schema="trajectory.expected_scene_identity.v1", scene_identity=ident, physics_identity=ident, inputs=inputs, reference_binding_identity=native_binding,
                sources=dict(clip=str(clip_path.parent), config=str(config_path), reference=str(ref_path)))
