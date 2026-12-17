"""Gate for the rigid push fix (2026-12-17): the new default must equal the pre-registered
`rigid_trunk_push` diagnostic of the spine-fixes run, the legacy switch must equal that run's
`rigid`, and a spined variant must be untouched. Exact string equality of every stored column.

    python scripts/verify_rigid_push_fix.py --processes 2      # ~12 min on 2 cores
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time

import run_actuator_sweep as sweep_lib

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.spine_variants import load_spine_variants
from cat01.mujoco_sim.push import run_trials

REFERENCE = REPO_ROOT / "results" / "spine_fixes" / "20261217-020425"
OUT = REPO_ROOT / "results" / "rigid_push_fix" / "verification.json"
UNIT = ("state", "direction", "impulse", "duration", "seed")
# (variant run now, legacy switch, stored variant it must equal)
CASES = [
    ("rigid", False, "rigid_trunk_push"),
    ("rigid", True, "rigid"),
    ("servo_k320_active", False, "servo_k320_active"),
]


def as_stored(rows: list[dict]) -> list[dict]:
    """Round-trip through CSV text, so values compare exactly as they are stored."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return list(csv.DictReader(io.StringIO(buf.getvalue())))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=2)
    args = ap.parse_args()
    grid, known = load_yaml(sweep_lib.PUSH), load_spine_variants()
    stored = sweep_lib.read_csv(REFERENCE / "trials.csv")
    out = {"reference_run": REFERENCE.name, "cases": []}
    for name, legacy, ref_name in CASES:
        t0 = time.time()
        specs = sweep_lib.push_specs(name, known[name], grid, True, legacy)
        new = {tuple(r[k] for k in UNIT): r for r in as_stored(run_trials(specs, args.processes))}
        old = {tuple(r[k] for k in UNIT): r for r in stored if r["variant"] == ref_name}
        cols = [c for c in next(iter(new.values())) if c in next(iter(old.values()))]
        same = sum(k in old and all(new[k][c] == old[k][c] for c in cols) for k in new)
        case = dict(
            ran=name,
            legacy_rigid_push=legacy,
            must_equal=ref_name,
            trials=len(new),
            reference_trials=len(old),
            identical_in_every_shared_column=same,
            columns_compared=len(cols),
            survival=sum(r["fell"] == "False" for r in new.values()) / len(new),
        )
        out["cases"].append(case)
        print(json.dumps(case), f"({time.time() - t0:.0f} s)", flush=True)
    out["passed"] = all(
        c["trials"] == c["reference_trials"] == c["identical_in_every_shared_column"]
        for c in out["cases"]
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("PASSED" if out["passed"] else "FAILED")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
