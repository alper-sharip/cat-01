import json
import random

import numpy as np

from cat01.config import DEFAULT_ROBOT_CONFIG
from cat01.utils.reproducibility import config_hash, seed_everything, start_run


def test_seed_everything_is_repeatable():
    seed_everything(123)
    a = (random.random(), np.random.rand())
    seed_everything(123)
    b = (random.random(), np.random.rand())
    assert a == b


def test_config_hash_ignores_key_order_but_not_values():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_config_hash_accepts_file_path():
    assert len(config_hash(DEFAULT_ROBOT_CONFIG)) == 16


def test_start_run_writes_manifest(tmp_path):
    m = start_run(
        "unit-test", seed=7, config_paths={"robot": DEFAULT_ROBOT_CONFIG}, out_dir=tmp_path
    )
    data = json.loads((tmp_path / "manifest.json").read_text())
    assert data["seed"] == 7
    assert data["configs"]["robot"] == m.configs["robot"]
    assert "commit" in data["git"]


def test_git_state_ignores_generated_results(tmp_path):
    import subprocess

    from cat01.utils.reproducibility import git_state

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "out.csv").write_text("generated")
    assert git_state(tmp_path)["dirty"] is False
    (tmp_path / "new_script.py").write_text("print()")
    assert git_state(tmp_path)["dirty"] is True
