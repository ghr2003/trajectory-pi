"""File entry point for the common stage runner."""
from pathlib import Path
import sys

_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)
import core  # noqa: E402,F401
import pass1  # noqa: E402,F401
from scene_adapter.__main__ import main

if __name__ == '__main__':
    raise SystemExit(main())
