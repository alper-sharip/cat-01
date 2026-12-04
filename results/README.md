# results/

Generated outputs, never edited by hand.

| Folder | Produced by | Tracked |
|---|---|---|
| `reports/` | the scripts below (Markdown reports) | yes |
| `figures/` | `run_push_experiment.py` (PNG); videos via `render_video.py` | PNG yes, MP4 no (release assets) |
| `m4_validation/`, `m5_m6_locomotion/`, `tuning/`, `push/`, `explore_spine_stiffness/` | one run directory per script: `manifest.json` (git commit, config hashes, seed, versions), raw CSV, summary | yes (latest run only) |

Every run directory's `manifest.json` records the commit it ran from and whether
the working tree was clean. The committed runs were all produced from a clean tree.
