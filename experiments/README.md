# Experiments

One folder per core experiment. Each will contain a protocol (`protocol.md`)
and a config (`config.yaml`) describing conditions, disturbance schedules,
number of trials and seeds. Raw outputs go to `results/` (git-ignored) with a
`manifest.json` written by `cat01.utils.reproducibility.start_run`.

| Folder | Experiment | Milestone | Status |
|---|---|---|---|
| `disturbance_recovery/` | 1. Push recovery | 7 | planned |
| `spine_control/` | 2. Rigid vs locked vs active spine | 6–7 | planned |
| `self_righting/` | 3. Self-righting (ground + aerial) | 9 | planned |
| `locomotion/` | 4. Terrain locomotion | 5, 9 | planned |

Protocols, metrics and statistics are defined in `docs/experiments.md`.
