"""Isolated Pass 1 (RGB + SAM3 + Mocap + Scene/Authoring Adapters)."""
from ._namespace import build_pass1_pythonpath, install_pass1_namespace

install_pass1_namespace()
__all__ = ["build_pass1_pythonpath", "install_pass1_namespace"]
