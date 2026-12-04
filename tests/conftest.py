"""Shared pytest setup.

Tests marked ``@pytest.mark.isaac`` need Isaac Sim/Lab and are skipped
automatically wherever those aren't installed (e.g. the Mac and CI).
"""

import importlib.util

import pytest


def _isaac_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("isaacsim", "isaaclab"))


def pytest_collection_modifyitems(config, items):
    if _isaac_available():
        return
    skip = pytest.mark.skip(reason="Isaac Sim / Isaac Lab not installed on this machine")
    for item in items:
        if "isaac" in item.keywords:
            item.add_marker(skip)
