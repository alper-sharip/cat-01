"""Shared pytest setup.

Tests marked ``@pytest.mark.isaac`` need Isaac Lab and are skipped
automatically wherever it isn't installed (e.g. the Mac and CI). Isaac Sim is
optional in Isaac Lab 3.0 (Newton runs without it); tests that need PhysX via
Isaac Sim check for it themselves.
"""

import importlib.util

import pytest


def _isaac_available() -> bool:
    return importlib.util.find_spec("isaaclab") is not None


def pytest_collection_modifyitems(config, items):
    if _isaac_available():
        return
    skip = pytest.mark.skip(reason="Isaac Lab not installed on this machine")
    for item in items:
        if "isaac" in item.keywords:
            item.add_marker(skip)
