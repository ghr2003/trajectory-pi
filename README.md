# spline-rpc-clean

Clean, modular bimanual physical trajectory synthesis, verification, and deterministic replay framework.

## Architecture Overview

```text
spline-rpc-clean/
├── core/                  # Byte-frozen physics/review kernels, MuJoCo sim kernel & minimal shims
│   ├── _namespace.py      # Acyclic federated namespace router (zero reverse imports)
│   ├── frozen/            # SHA-256 locked evaluation & phase interaction contracts
│   ├── sim/               # MuJoCo replay, clock, command plan, contact & geometry kernel
│   ├── review/            # Multi-view triptych renderer
│   └── shims/             # Minimal frozen compatibility layer (< 1,500 LOC)
├── pass1/                 # Isolated Pass 1 pipeline (RGB + SAM3 + Mocap + Stage 2/3 retargeting)
├── workbench/             # White-box Pass 2 Workbench (11 primitives + 5 attributes + ctx.math)
├── harness/               # Authoritative ledger, 3-layer Goal state, VerifierAdapter & JSON-RPC server
├── pi/                    # Node.js >= 22.19 controller runtime, bounded context & LLM bridge
│   ├── session.mjs        # Level-0 prompt, Hook 1/3/4 lifecycle & session relay controller
│   ├── context.mjs        # Bounded WORKING.json projection, rolling K-group image retention & compaction
│   ├── llm_bridge.mjs     # Isolated JSON-stdin/stdout bridge over pi/model_runtime.mjs
│   ├── domain.mjs         # Persistent JSON-RPC transport (local pipe or SSH)
│   └── pass1*.mjs         # Pass 1 Node controller modules
├── cli/                   # Open-source CLI entrypoints (zero hardcoded hosts/paths)
│   ├── run_pass2.py       # Pass 2 run preparation & launch entrypoint
│   ├── controller_guard.py# Single-owner flock launcher with configurable Node binary
│   ├── bootstrap_run.py   # Explicit Pass 2 run & GOAL_STATE initializer
│   ├── observe_pass2.py   # Read-only telemetry & GOAL_STATE snapshot observer
│   └── deploy.py          # git ls-files release archive builder & SSH installer
├── verifier/              # Blinded independent visual verifier (via pi/llm_bridge.mjs)
├── motor_memory/          # Pluggable multimodal episodic memory (default mode="off")
└── tests/                 # Dual-MuJoCo Python & Node v24 producer-to-consumer integration suites
```

## Setup

### 1. Python Environment

Python `>= 3.11` with `numpy`, `scipy`, and `mujoco` (`>= 3.3.7`; tested on both `3.3.7` and `4.0.1`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Node.js Runtime (`pi/`)

Requires Node.js `>= 22.19.0`:

```bash
cd pi
npm ci
```

If `node` is installed outside your default `PATH`, export `NODE_BIN` or pass `--node`:

```bash
export NODE_BIN=/path/to/node
```

### 3. Configuration Template (`machine.json`)

Copy `machine.example.json` to `machine.json` (gitignored) and populate placeholders for your environment, or pass overrides via CLI flags and environment variables:

```bash
cp machine.example.json machine.json
```

Supported environment variables for `cli/deploy.py` and `cli/controller_guard.py`:
- `NODE_BIN`: Explicit path to the Node.js `>= 22.19.0` executable.
- `SPLINE_RPC_HOST`: SSH target host for remote deployment.
- `SPLINE_RPC_WORKSPACE`: Remote workspace directory.
- `SPLINE_RPC_RELEASE_BASE`: Remote immutable release base directory.
- `SPLINE_RPC_PYTHON`: Remote Python interpreter path.

## CLI Usage

- **Prepare a Pass 2 run without launching**:
  ```bash
  python -m cli.run_pass2 --run-dir .runs/demo_pass2 --config machine.json --stop-after-reference-s 15 --prepare-only
  ```
- **Launch Pass 2 controller under guardian lock**:
  ```bash
  python -m cli.run_pass2 --run-dir .runs/demo_pass2 --node "$NODE_BIN"
  ```
- **Bootstrap a run directory from JSON config**:
  ```bash
  python -m cli.bootstrap_run --config run_config.json
  ```
- **Inspect an active or completed Pass 2 run (read-only)**:
  ```bash
  python -m cli.observe_pass2 .runs/demo_pass2 --pretty
  ```
- **Build a clean `git ls-files` deployment archive (and optionally deploy)**:
  ```bash
  python -m cli.deploy --build --output dist/
  python -m cli.deploy --deploy --host "${SPLINE_RPC_HOST}" --release-base "${SPLINE_RPC_RELEASE_BASE}"
  ```
- **Invoke isolated LLM bridge (`openai-codex / gpt-6.3-astra`, `thinking='high'`)**:
  ```bash
  echo '{"system_prompt":"...","user_text":"...","images":[{"path":"frame.png"}]}' | node pi/llm_bridge.mjs
  ```

## Verification Across Runtimes

1. **Python Gate (MuJoCo 4.0.1)**:
   ```bash
   PYTHONPATH=. python -m pytest tests -q
   ```
2. **Python Compatibility Gate (MuJoCo 3.3.7)**:
   ```bash
   PYTHONPATH=. /path/to/mujoco337-venv/bin/python -m pytest tests -q
   ```
3. **Node.js v24 Gate**:
   ```bash
   PYTHONPATH=".:pass1" node --test pi/tests/*.test.mjs
   ```
4. **Hygiene & Line-Count Audit**:
   Ensure `core/frozen/` SHA-256 digests match the specification, `core/shims/` stays under 1,500 lines, and `git ls-files` contains zero private local paths or hostnames.
