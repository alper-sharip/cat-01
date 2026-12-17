# results/

Generated outputs, never edited by hand.

| Folder | Produced by | Tracked |
|---|---|---|
| `reports/` | the scripts below (Markdown reports) | yes |
| `figures/` | `run_push_experiment.py` (PNG); videos via `render_video.py` | PNG yes, MP4 no (release assets) |
| `m4_validation/`, `m5_m6_locomotion/`, `tuning/`, `push/`, `explore_spine_stiffness/` | one run directory per script: `manifest.json` (git commit, config hashes, seed, versions), raw CSV, summary | yes (latest run only) |
| `spine_fixes_stability/`, `reflex_calibration/`, `spine_fixes/` | `run_spine_fixes.py --stability`, `calibrate_reflex.py`, `run_spine_fixes.py` (in that order) | yes; the 9 MB `spine_fixes/<run>/trials.csv` is committed as `trials.csv.gz` |
| `actuator_sweep/` | `run_actuator_sweep.py` | no (raw trials are local only; the report and figure are tracked) |

Every run directory's `manifest.json` records the commit it ran from and whether
the working tree was clean. The committed runs were all produced from a clean tree.
