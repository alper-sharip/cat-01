"""``cat01-doctor``: report what this machine can do for CAT-01.

Run it on the Mac and on the GPU host. It never installs anything; it only
reports. Two roles are recognised:

* local-dev  — can run pure-Python code and unit tests (any OS).
* gpu-host   — additionally has an NVIDIA GPU, CUDA PyTorch and Isaac Lab.
  Isaac Sim is optional in Isaac Lab 3.0 (Newton runs without it) but is
  needed for our default PhysX backend and RTX rendering.

Exit code is 0 when the local-dev requirements are met (so CI can use it),
1 otherwise. Missing Isaac components are reported, not treated as failures.
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass

from cat01.config import REPO_ROOT, load_yaml

PLATFORM_CONFIG = REPO_ROOT / "configs" / "platform.yaml"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True  # required for local-dev role


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in text.split(".")[:2])


def _pkg_version(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def _has_module(name: str) -> bool:
    # find_spec avoids actually importing (importing isaacsim boots Omniverse).
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def gather_checks() -> list[Check]:
    pins = load_yaml(PLATFORM_CONFIG)
    py_min = pins["local_dev"]["python_min"]
    py_now = f"{sys.version_info.major}.{sys.version_info.minor}"
    checks = [
        Check(
            "python",
            _version_tuple(py_now) >= _version_tuple(py_min),
            f"{py_now} (need >= {py_min}; Isaac Lab {pins['primary']['isaac_lab']} "
            f"uses {pins['primary']['python']})",
        ),
        Check("os", True, f"{platform.system()} {platform.release()} ({platform.machine()})"),
    ]
    for dist in ("numpy", "pyyaml"):
        v = _pkg_version(dist)
        checks.append(Check(dist, v is not None, v or "missing — pip install -e '.[dev]'"))

    smi = shutil.which("nvidia-smi")
    gpu_detail = "no nvidia-smi (expected on the Mac)"
    gpu_ok = False
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip()
            gpu_ok, gpu_detail = bool(out), out or "nvidia-smi returned nothing"
        except (subprocess.SubprocessError, OSError) as exc:
            gpu_detail = f"nvidia-smi failed: {exc}"
    checks.append(Check("nvidia_gpu", gpu_ok, gpu_detail, required=False))

    torch_v = _pkg_version("torch")
    torch_detail = "not installed (installed by Isaac Lab on the GPU host)"
    torch_cuda = False
    if torch_v:
        try:
            import torch  # noqa: PLC0415 - optional, heavy import

            torch_cuda = bool(torch.cuda.is_available())
            torch_detail = f"{torch_v}, CUDA available: {torch_cuda}"
        except Exception as exc:  # pragma: no cover - depends on host
            torch_detail = f"{torch_v}, import failed: {exc}"
    checks.append(Check("torch_cuda", torch_cuda, torch_detail, required=False))

    for mod, want in (
        ("isaacsim", pins["primary"]["isaac_sim"]),
        ("isaaclab", pins["primary"]["isaac_lab"]),
    ):
        found = _has_module(mod)
        note = "GPU host only" if mod == "isaaclab" else "needed for PhysX backend + rendering"
        detail = f"found (target {want})" if found else f"not found (target {want}; {note})"
        checks.append(Check(mod, found, detail, required=False))
    return checks


def role(checks: list[Check]) -> str:
    by = {c.name: c for c in checks}
    if not all(c.ok for c in checks if c.required):
        return "incomplete"
    if all(by[n].ok for n in ("nvidia_gpu", "torch_cuda", "isaaclab")):
        return "gpu-host" if by["isaacsim"].ok else "gpu-host (Newton only)"
    return "local-dev"


def main(argv: list[str] | None = None) -> int:
    checks = gather_checks()
    width = max(len(c.name) for c in checks)
    print("CAT-01 environment doctor\n")
    for c in checks:
        mark = "ok " if c.ok else ("!! " if c.required else "-- ")
        print(f"  [{mark}] {c.name:<{width}}  {c.detail}")
    r = role(checks)
    print(f"\nRole: {r}")
    if r == "local-dev":
        print(
            "  Pure-Python work and unit tests run here. Simulation and training run on the\n"
            "  remote NVIDIA host — see docs/simulation_setup.md."
        )
    elif r == "gpu-host (Newton only)":
        print(
            "  Newton backend works. For PhysX (our default), install Isaac Lab's isaacsim extra."
        )
    elif r == "incomplete":
        print("  Fix the [!!] items above, then re-run.")
    return 0 if r != "incomplete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
