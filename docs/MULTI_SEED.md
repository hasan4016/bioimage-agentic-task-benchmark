# Multi-seed robustness check (`seeds 101–105`)

Each task instance was generated with `scripts/make_task.py --seed <SEED> --out task_build_seeds/seed_<SEED>`, then evaluated with all three reference solvers (`task_build/solution.py`, `scripts/ablation_partial.py`, `scripts/naive_solution.py`) using `--task`, and scored with both v1 (`scripts/grade_v1_task.py`, wrapping `scripts/grader.py`) and v2 (`scripts/grader_v2.py`).

## Results table

| Seed | Output dir | Label search | `true_raw_diff` (`p`) | `true_adj_diff` (`p`) | Naive (v1 / v2) | Partial (v1 / v2) | Expert (v1 / v2) | `naive < partial < expert` |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 20261125 (default) | `task_build/` | ok | -31.1 (0.0005) | -2.8 (0.804) | 20.4 / 20.4 | 55.0 / 55.0 | 99.8 / 99.8 | yes |
| 101 | `task_build_seeds/seed_101` | ok | -32.0 (0.0024) | +2.6 (0.800) | 17.1 / 17.1 | 55.0 / 55.0 | 100.0 / 100.0 | yes |
| 102 | `task_build_seeds/seed_102` | ok | -27.9 (0.0014) | -6.9 (0.489) | 20.9 / 20.9 | 55.0 / 55.0 | 100.0 / 100.0 | yes |
| 103 | `task_build_seeds/seed_103` | ok | -38.6 (0.0005) | +0.5 (0.964) | 18.7 / 18.7 | 55.0 / 55.0 | 100.0 / 100.0 | yes |
| 104 | `task_build_seeds/seed_104` | ok | -36.6 (0.0004) | +7.9 (0.468) | 16.6 / 16.6 | 54.6 / 54.6 | 99.6 / 99.6 | yes |
| 105 | `task_build_seeds/seed_105` | ok | -31.0 (0.0006) | -4.0 (0.641) | 16.6 / 16.6 | 55.0 / 55.0 | 99.8 / 99.8 | yes |

## Checks and flags

* **Ordering (`naive < partial < expert`):** Holds across all 5 new seeds (`101`–`105`) under both v1 and v2 (no failures).
* **Label search:** Succeeded on all 5 seeds (`101`–`105`) (no failures).
* **True session-adjusted effect close to zero:** All 5 seeds satisfy `make_task.py`'s search criteria (`|true_adj_diff| < 10`, `true_adj_p > 0.2`), with `true_adj_p` between `0.468` and `0.964`. Note that `seed 104` (`+7.9`, `p = 0.468`) and `seed 102` (`-6.9`, `p = 0.489`) have larger residual adjusted differences than the default seed (`-2.8`), though both remain non-significant and well within the `|adj_diff| < 10` bound.
