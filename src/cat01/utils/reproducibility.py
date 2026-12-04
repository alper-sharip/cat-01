"""Seeding and run manifests — the backbone of "never fabricate results".

Every experiment or training run writes a ``manifest.json`` next to its
outputs recording *exactly* what produced them: git commit (and whether the
working tree had uncommitted changes), a hash of every config used, the seed,
and software versions. If a number in a figure can't be traced back to a
manifest, it doesn't go in a report.

Pure Python; torch is used only if it happens to be installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cat01 import __version__
from cat01.config import REPO_ROOT


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if present) PyTorch RNGs.

    Note: GPU physics (PhysX) and some CUDA kernels are not bit-for-bit
    deterministic even with fixed seeds. We therefore treat reproducibility
    as "same distribution of outcomes over many seeds", and always report
    results across several seeds rather than one lucky run.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)  # affects subprocesses only
    try:
        import torch  # noqa: PLC0415 - optional

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def config_hash(config: Any) -> str:
    """Stable short hash of a config (dict or YAML file path).

    Keys are sorted before hashing, so reordering a YAML file does not change
    the hash, but changing any value does.
    """
    if isinstance(config, str | Path):
        with open(config, encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """Current commit and whether the code/configs have uncommitted changes.

    ``results/`` is excluded: a chain of scripts writes outputs there, and
    generated outputs are not the code that produced them. Anything else
    modified or untracked (a new script, an edited config) makes the run dirty.
    """

    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip()
        except (subprocess.SubprocessError, OSError):
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--", ".", ":(exclude)results")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


@dataclass
class RunManifest:
    run_name: str
    seed: int
    configs: dict[str, str]  # config name -> hash
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    cat01_version: str = __version__
    git: dict[str, Any] = field(default_factory=git_state)
    python: str = field(default_factory=lambda: sys.version.split()[0])
    platform: str = field(default_factory=platform.platform)
    notes: str = ""

    def write(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "manifest.json"
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path


def start_run(
    run_name: str,
    seed: int,
    config_paths: dict[str, str | Path],
    out_dir: str | Path,
    notes: str = "",
) -> RunManifest:
    """Seed RNGs, hash configs and write the manifest. Call at the top of every run."""
    seed_everything(seed)
    manifest = RunManifest(
        run_name=run_name,
        seed=seed,
        configs={name: config_hash(p) for name, p in config_paths.items()},
        notes=notes,
    )
    manifest.write(out_dir)
    return manifest
