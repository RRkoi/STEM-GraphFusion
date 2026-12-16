# Reproduction checklist — v1.0.0

## Included scope

SGF and Image-only only. This package does not include the other paper baseline implementations and does not claim to rerun the complete baseline table.

| Paper item within scope | Configuration | Command / output |
|---|---|---|
| Image-only and SGF results | configs/paper_protocol.json; seed 42; configs/fovs.json | sgf.cli train --methods image sgf; work-directory runs/seed42 |
| Three-seed repetitions | Seeds 42, 43, 44; same FOVs and splits | sgf.cli train --methods image sgf --seeds 43 44 after seed 42 |
| Seed-42 core-method aggregation | Equal FOV weighting | tools/aggregate_runs.py --seed 42 |

See README.md for complete commands and required path arguments. Generated results are written to the user-specified work directory; result caches and checkpoints are not included. For evaluation without training, supply trusted checkpoints using the README evaluation command. Training provides the alternative when checkpoints are unavailable.

## Validation and publication

- The retained model and training definitions and numerical configurations are unchanged.
- Syntax, imports, CLI options and retained-model equivalence checked after scope reduction.
- Fixed 13-FOV split/topology files and integrity manifest checked.
- One-FOV preprocessing and graph checkpoint evaluation, plus eight image forwards, were checked during package preparation; full-table training has not been rerun.
- Apache License 2.0 is provided in LICENSE; NOTICE states Copyright 2026 Xinru Lin.
- A real code DOI must be supplied after archival publication.
- Source repository: https://github.com/RRkoi/STEM-GraphFusion.
- No software archive DOI has been assigned.
