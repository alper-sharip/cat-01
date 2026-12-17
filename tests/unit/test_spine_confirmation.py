"""Pre-registration config and decision rules of the spine confirmation run."""

import sys

import numpy as np
import pytest

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.spine_variants import load_spine_variants

sys.path.insert(0, str(REPO_ROOT / "scripts"))
conf = pytest.importorskip("run_spine_confirmation")

CFG = load_yaml(conf.CONFIG)


def test_config_resolves_and_uses_fresh_seeds():
    known = load_spine_variants()
    names = set(CFG["run_order"])
    assert names <= set(known)
    for t in [CFG["primary"], *CFG["secondary"]]:
        assert {t["a"], t["b"]} <= names
    seeds = conf.seed_range(CFG)
    assert len(seeds) == 20
    assert min(seeds) >= 10 and max(seeds) < 1000  # not evaluation 0-9, not tuning 1000+
    assert not any(known[n].get("extra_mass_per_motor") for n in names)
    assert not any(known[n].get("push_at_trunk") for n in names)


def _pair(a_rate_extra: int, n_seeds: int = 20, per_seed: int = 50):
    """b survives every other push; a additionally survives `a_rate_extra` more per seed."""
    sa, sb = {}, {}
    for s in range(n_seeds):
        for i in range(per_seed):
            k = ("stand", "left", str(i), "0.1", str(s))
            sb[k] = i % 2 == 0
            sa[k] = sb[k] or i < 2 * a_rate_extra and i % 2 == 1
    return sa, sb


def test_compare_counts_discordant_pushes_and_seeds():
    sa, sb = _pair(3)
    c = conf.compare(sa, sb, 500)
    assert c["n"] == 1000
    assert c["a_survived_b_fell"] == 60 and c["b_survived_a_fell"] == 0
    assert c["diff"] == pytest.approx(0.06)
    assert c["ci"][0] > 0 and c["mcnemar_p"] < 1e-6
    assert c["seeds_a_ahead"] == 20 and c["seeds_b_ahead"] == 0
    np.testing.assert_allclose(c["seed_cluster_ci"], [0.06, 0.06])  # every seed is identical


def test_verdicts_follow_the_registered_rules():
    def c(lo, hi, cluster_lo=None):
        cl = lo if cluster_lo is None else cluster_lo
        return {"ci": [lo, hi], "seed_cluster_ci": [cl, hi]}

    assert conf.verdict("primary", c(0.002, 0.02), 0.01) == "CONFIRMED"
    assert conf.verdict("primary", c(0.002, 0.02, -0.001), 0.01).startswith("CONFIRMED (")
    assert conf.verdict("primary", c(-0.002, 0.02), 0.01) == "NOT CONFIRMED"
    assert conf.verdict("primary", c(-0.02, -0.002), 0.01) == "CONTRADICTED"
    assert conf.verdict("greater", c(0.001, 0.01), 0.01) == "supported"
    assert conf.verdict("less", c(-0.02, -0.001), 0.01) == "supported"
    assert conf.verdict("less", c(-0.02, 0.001), 0.01) == "not supported"
    assert conf.verdict("equivalence", c(-0.004, 0.006), 0.01) == "supported"
    assert conf.verdict("equivalence", c(-0.012, 0.006), 0.01) == "not supported"
    assert conf.verdict("report", c(-1, 1), 0.01) == "reported"
