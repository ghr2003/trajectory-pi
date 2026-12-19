"""Per-GPU memory reservations and CPU phase bookkeeping."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

ENV = "TRAJECTORY_GPU_RESOURCE_CONFIG"


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def _identity(pid):
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat")
        return stat.read_text().rsplit(")", 1)[1].split()[19] if stat.exists() else "alive"
    except PermissionError:
        return "alive"
    except (ProcessLookupError, FileNotFoundError, IndexError):
        return None


def _is_descendant(pid, owner):
    for _ in range(64):
        if pid == owner:
            return True
        stat = Path(f"/proc/{pid}/stat")
        try:
            if stat.exists():
                pid = int(stat.read_text().rsplit(")", 1)[1].split()[1])
            else:
                out = subprocess.check_output(["ps", "-p", str(pid), "-o", "ppid="], text=True, timeout=5).strip()
                if not out:
                    return False
                pid = int(out)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return False
        if pid <= 1:
            return False
    return False


def gpu_snapshot():
    devices = {}
    for line in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,memory.total,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).splitlines():
        idx, key, pci, total, used = [x.strip() for x in line.split(",")]
        devices[idx] = dict(uuid=key, pci_bus_id=pci, total_mib=float(total), used_mib=float(used), processes=[])
    for ordinal, dev in enumerate(sorted(devices.values(), key=lambda d: d["pci_bus_id"])):
        dev["cuda_ordinal"] = ordinal
    for line in subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).splitlines():
        key, pid, mem = [x.strip() for x in line.split(",")]
        if mem.replace(".", "", 1).isdigit():
            for dev in devices.values():
                if dev["uuid"] == key:
                    dev["processes"].append(dict(pid=int(pid), process_start=_identity(int(pid)), memory_mib=float(mem)))
    return devices


def validate(config):
    if config.get("schema") != "trajectory.gpu_resources.v1":
        raise ValueError("Invalid GPU resources schema")
    for key in ("state_dir", "legacy_lock"):
        if not Path(config[key]).is_absolute():
            raise ValueError("Resource paths must be absolute")
    if not config.get("devices") or not isinstance(config.get("policies"), dict):
        raise ValueError("GPU devices and policies required")
    for key in ("reserve_mib", "timeout_s"):
        if type(config[key]) not in (int, float) or not 0 <= config[key] < float("inf"):
            raise ValueError("Invalid resource budget")
    for p in config["policies"].values():
        if p["mode"] not in ("budget", "exclusive") or str(p["device"]) not in config["devices"]:
            raise ValueError("Invalid GPU resource policy")
        if p["mode"] == "budget" and (type(p["memory_mib"]) is not int or p["memory_mib"] <= 0):
            raise ValueError("Positive per-job memory reservation required")
    return config


def config_from_environment():
    path = os.environ.get(ENV)
    return None if not path else validate(json.loads(Path(path).read_text()))


def configure(deployment, root):
    config = deployment.get("compute_resources")
    if config is None:
        return
    validate(config)
    cur = config_from_environment()
    if cur is not None and cur != config:
        raise ValueError("GPU resource deployment differs from caller")
    path = Path(root) / "inputs/GPU_RESOURCES.json"
    write(path, config)
    os.environ[ENV] = str(path)


def operation_phase(name, requires_lock, parameters=None):
    if name in ("repair_run", "trajectory_repair_run", "start", "publish_reference", "reconstruct_register", "reconstruct_extract"):
        return "phases"
    if name in ("repair_geometry", "repair_probe", "repair_optimize", "repair_verify"):
        return name
    if name in ("inspect_scene", "prepare_authoring", "reconstruct_scene"):
        return "physics"
    if name == "forecast" and any((parameters or {}).get(k) for k in ("reference_tracking_artifact_id", "object_progress_artifact_id")):
        return "physics"
    if name in ("inspect_replay", "reconstruct_probe", "dexpilot", "warmup", "execute_prefix", "replay", "reference_release", "perturb") or (name == "forecast" and (parameters or {}).get("backend") == "native"):
        return "cpu"
    if name in ("render", "preview", "preview_reference"):
        return "render"
    return "physics" if requires_lock else "cpu"


def _read_ledger(path):
    if not path.exists():
        return {}
    return {t: r for t, r in json.loads(path.read_text()).items() if (obs := _identity(r["owner_pid"])) in ("alive", r["owner_start"])}


@contextlib.contextmanager
def scope(config, kind, receipt_path=None, *, output=None, probe=gpu_snapshot):
    if config is None or kind in ("cpu", "phases"):
        yield None
        return
    validate(config)
    policy = config["policies"][kind]
    device, root = str(policy["device"]), Path(config["state_dir"])
    root.mkdir(parents=True, exist_ok=True)
    ledger, token = root / "leases.json", uuid.uuid4().hex
    deadline, started = time.monotonic() + config["timeout_s"], time.monotonic()
    lease = stream = None
    proof = Path(receipt_path) if receipt_path else root / (token + ".json")
    req = dict(owner_pid=os.getpid(), owner_start=_identity(os.getpid()))
    while lease is None:
        stream = open(config["legacy_lock"], "a")
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            stream = None
        if stream is not None:
            try:
                with (root / "ledger.lock").open("a") as guard:
                    fcntl.flock(guard, fcntl.LOCK_EX)
                    claims = _read_ledger(ledger)
                    gpu = probe()[device]
                    active = [v for v in claims.values() if v["gpu_uuid"] == gpu["uuid"]]
                    avail = gpu["total_mib"] - config["reserve_mib"]
                    owned = sum(p["memory_mib"] for p in gpu.get("processes", []) if any(_is_descendant(p["pid"], r["owner_pid"]) for r in active))
                    ext = max(0.0, gpu["used_mib"] - owned)
                    mem = max(0.0, avail - ext) if policy["mode"] == "exclusive" else float(policy["memory_mib"])
                    fits = (not active and mem > 0) if policy["mode"] == "exclusive" else (not any(r["exclusive"] for r in active) and sum(r["reserved_mib"] for r in active) + ext + mem <= avail)
                    if fits:
                        lease = dict(schema="trajectory.gpu_lease.v1", status="RUNNING", token=token, kind=kind, **req, gpu_uuid=gpu["uuid"], device=device, cuda_ordinal=gpu.get("cuda_ordinal", int(device)), reserved_mib=mem, total_mib=gpu["total_mib"], exclusive=policy["mode"] == "exclusive", state_dir=str(root), legacy_lock=config["legacy_lock"], output=str(output) if output else None, started_unix_s=time.time(), wait_s=time.monotonic() - started)
                        claims[token] = lease
                    write(ledger, claims)
            except BaseException:
                stream.close()
                raise
            if lease is None:
                stream.close()
                stream = None
        if lease is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("GPU resource admission timed out; admission_snapshot=" + str(proof))
            time.sleep(0.1)
    status = "FAILED"
    try:
        write(proof, lease)
        yield dict(lease, fd=stream.fileno(), proof_path=str(proof))
        status = "COMPLETED"
    finally:
        try:
            with (root / "ledger.lock").open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                claims = _read_ledger(ledger)
                claims.pop(token, None)
                write(ledger, claims)
            write(proof, dict(lease, status=status, ended_unix_s=time.time()))
        finally:
            stream.close()


def environment(lease):
    return {} if lease is None else {"CUDA_VISIBLE_DEVICES": str(lease["cuda_ordinal"]), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


@contextlib.contextmanager
def phase(kind, receipt_path, *, output=None):
    with scope(config_from_environment(), kind, receipt_path, output=output) as lease:
        yield lease
