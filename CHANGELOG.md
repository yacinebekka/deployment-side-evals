# Changelog

## 0.4.0 (unreleased)

A library release: an installable package with tests, input checks and continuous integration. The numbers are those of version 0.3.0, the code the preprint was written with, except for the fixes listed below, which only concern inputs that version 0.3.0 handled wrongly.

### Changed

- The package installs as `deployment-side-evals` (it was `factor-table`) and still imports as `factor_table`. The single file `factor_table.py` is now the package `src/factor_table/`, split by role: design, study, estimation, inference, tables, comparisons, planning, report. Every name of version 0.3.0 is still exported.
- Python 3.10 or later is required (it was 3.9, which the simulation script did not actually support).
- `Study` is frozen and keeps read-only copies of its arrays.
- `Study` prints with `|` separators instead of semicolons.
- `format_table` shows `n/a` where a number could not be computed (it showed `nan`).
- `audit_size`, `variance`, `power` and the other planning formulas return a float for numbers and an array for arrays.
- `sim_checks.py` moved to `scripts/`. Its checks and figures are unchanged.

### Added

- `Study.from_long`, which builds a study from the long table of an evaluation run, with checks on task IDs, levels and completeness, and `Study.task_ids`.
- `sample_audit`, which draws the audit at random, inside categories if needed.
- Typed errors, all subclasses of `ValueError`: `GridError`, `ShapeError`, `NonFiniteScoreError`, `AuditMaskError`, `TaskIdError`, `CategoryError`, `UnknownNameError`, `PlanningInputError`.
- `DegenerateVarianceWarning`, emitted when a test cannot be computed and is reported as NaN.
- `FACTOR_TABLE_COLUMNS`, `Grid.factor_names`, `Grid.factor_index`, `Grid.level_of`, `Grid.config_index`.
- A test suite (golden outputs of version 0.3.0, mathematical invariants, edge cases, planning formulas, README examples), type annotations, ruff, mypy and GitHub Actions.

### Fixed

- `budget` with a negative `rho` returned a negative number of judged tasks, and `cost_factor` understated the cost. Only `rho**2` matters, so both now use the absolute value. A `rho` of one or more in absolute value is refused.
- Whether a contrast is zero was decided with fixed thresholds, so results depended on the units of the scores (all scores times 1e-7 changed the effects), and a contrast that is zero on paper but not in floating point gave a meaningless p-value instead of NaN. Thresholds are now relative to the size of the scores.
- Duplicate factor names silently overwrote rows of the table. A factor name containing `" x "` broke `joint_tests`. A factor with one level, or with a repeated level, crashed or produced duplicate configurations. All are now refused with `GridError`.
- `comparison` and `pairwise` accepted only the text form of a category label, while `planned` accepted both. All three accept both.
- `comparison(..., tests="any")` with fewer audited tasks than contrasts raised `ZeroDivisionError`. It now raises `AuditMaskError`.
- Infinite scores were accepted and turned the table into NaN. A missing category label gave a misleading message. Both are now refused with a clear error.
- `share_judge` divided by zero when the judge saw no difference between configurations.

## 0.3.0

The version the preprint was written with: the single file `factor_table.py` and `sim_checks.py`.
