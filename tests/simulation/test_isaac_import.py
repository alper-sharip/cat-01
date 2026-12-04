"""Smoke test for the GPU host. Skipped automatically without Isaac.

Milestone 3 will extend this into: load CAT-01 USD, step physics, check that
all 14 joints exist with the limits from configs/robot.yaml.
"""

import importlib.util

import pytest


@pytest.mark.isaac
def test_isaac_modules_importable():
    assert importlib.util.find_spec("isaacsim") is not None
    assert importlib.util.find_spec("isaaclab") is not None
