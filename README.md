# Verified Feedback for Task-Aware Calibration of Long-Horizon Human Motion Predictions

Simulation code for the paper of the same name, accepted as a poster at the IEEE-RAS Humanoids 2026 Workshop *From Capability to Assurance: Trustworthy Humanoid Systems in Human Environments*.

**Authors:** Alan Nguyen and Ethan Justin Rojas (Independent Researchers)
**Paper:** OpenReview link to be added.

## Overview

The paper asks how a robot should use task assignments and delayed, noisy task-completion labels to calibrate long-horizon prediction regions around people. It compares three online conformal methods:

- **O1 (ungated):** every episode updates a per-task threshold.
- **O2 (filter-only):** only episodes the verifier labels as correct update the threshold.
- **O3 (two-tier, proposed):** verified-correct episodes update a per-task nominal bound. Verified-incorrect episodes update a separate off-nominal bound around a motion-only prediction. The prediction region is the union of the two.

The methods are evaluated open-loop (coverage by task and by outcome) and in a closed-loop crossing task with a sampling-based planner.

**Scope.** All results are synthetic and preliminary. The simulated people do not react to the robot, rare tasks are deliberately made harder, and the robot is a planar single integrator. The code tests whether the calibration logic behaves as intended. It does not show performance on real people or support any deployment claim.

## Repository contents

| Path | Contents |
| --- | --- |
| `sim/world.py` | 2D workspace, task definitions, simulated walkers, off-nominal episodes, verifier models |
| `sim/predictors.py` | k-NN motion-only and task-conditioned predictors, constant-velocity predictors, max-over-horizon score |
| `sim/calibration.py` | Static split conformal, pooled ACI, per-task O1/O2, two-tier O3 (Algorithm 1 in the paper) |
| `sim/run_experiments.py` | All open-loop experiments (Tables I–II, Figs. 1–3, v1 new-task ablation) |
| `sim/matched_coverage.py` | Hindsight single-tube comparison (Sec. V, "Cost") |
| `sim/closed_loop.py` | Closed-loop crossing task (Table III, Fig. 4) |
| `sim/make_figures.py` | Figs. 1–3, Table I and `summary.json` from the raw results |
| `results/` | Summary outputs of the runs reported in the paper: configs, JSON summaries, LaTeX tables, run logs |
| `paper/figs/` | The four figures as they appear in the paper |

The raw per-episode result files (`*.npz`, about 100 MB) are not included. The scripts regenerate them.

## Installation

Tested with Python 3.12.10, NumPy 2.5.5 and Matplotlib 3.11.2.

```bash
pip install -r requirements.txt
```

## Reproducing the results

Run all commands from the repository root, in this order. Step 2 reads the raw files that step 1 writes. Every run is seeded, so results reproduce exactly with the same NumPy version.

```bash
# 1. Open-loop experiments (Tables I-II, Figs. 1-3 data, v1 new-task ablation) -> results/v2/*.npz
python sim/run_experiments.py --seeds 30 --workers 6

# 2. Figures 1-3, Table I and summary.json -> paper/figs/, results/v2/
python sim/make_figures.py

# 3. Hindsight single-tube comparison -> results/v2/matched_coverage.json
python sim/matched_coverage.py

# 4. Closed loop (Table III, Fig. 4) -> results/closed_loop_*, paper/figs/fig4_closed_loop.pdf
python sim/closed_loop.py --seeds 10 --stride 4 --workers 6
```

**Runtime.**
- One open-loop run (one seed, one setting) takes about 25 s on one CPU core. Step 1 performs 500 runs, roughly 3.5 CPU-hours in total.
- Step 3 runs in a single process and repeats 30 open-loop runs, so it takes roughly 20–30 minutes.
- Step 4 takes roughly 10–15 minutes with 6 workers.
- To run a subset of step 1, pass `--only` with experiment-name prefixes, for example `--only main,verifier` (see `configs()` in `sim/run_experiments.py`).

**Memory.** The k-NN step needs up to about 2 GB of RAM per worker. On a machine with less memory, lower `--workers` (for example `--workers 2`).

### Seeds

| Experiment | Random generator |
| --- | --- |
| Open-loop runs | `numpy.random.default_rng(s)`, s = 0–29 (s = 0–9 for the η and D sweeps) |
| New-task experiments (v2 and v1) | `default_rng(1000 + s)`, s = 0–29 |
| Closed loop, human stream | Same as open loop, s = 0–9 |
| Closed loop, robot start/goal jitter | `default_rng(10000 + s)` |

### Paper results and their sources

| Paper item | Script (experiment names) | Output |
| --- | --- | --- |
| Table I, Figs. 1–2 | `run_experiments.py` (`main_eps*`), then `make_figures.py` | `results/v2/table_main.tex`, `paper/figs/fig1_*.pdf`, `paper/figs/fig2_*.pdf` |
| Table II | `run_experiments.py` (`verifier_*`, `cv_*`, `v1calib_*`, `sens_*`), then `make_figures.py` | `results/v2/summary.json` |
| Fig. 3 and new-task coverage (Sec. V, "New task") | `run_experiments.py` (`new_task`), then `make_figures.py` | `paper/figs/fig3_new_task.pdf`, `new_task_cov` in `results/v2/summary.json` |
| New-task coverage with v1 calibration (Sec. V, "New task") | `run_experiments.py` (`new_task_v1`), then `make_figures.py` | `new_task_v1_cov` in `results/v2/summary.json` |
| Hindsight single tube (Sec. V, "Cost") | `matched_coverage.py` | `results/v2/matched_coverage.json` |
| Table III, Fig. 4 | `closed_loop.py` | `results/closed_loop_summary.json`, `results/closed_loop_table.tex`, `paper/figs/fig4_closed_loop.pdf` |

**Note on `summary.json`.** Off-nominal metrics at ε = 0 are undefined (there are no off-nominal episodes) and are stored as `NaN`. Python's `json` module reads them, but strict JSON parsers reject them.

## Simulation details

Each subsection names the source file where its values are set.

### World and tasks (`sim/world.py`)

The workspace is 12 × 8 m with a 0.25 s time step. Predictors observe 8 steps (2 s) and predict 32 steps (8 s). Goal stations (m): (11, 1), (11, 4), (11, 7), (6, 7.5), (1, 7), (6, 0.5).

| Task | Frequency | Start centre (m) | Via-point (m) | Goal station | Lateral noise | Mean speed (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | 35% | (1, 2) | (4.5, 2.5) | 1 | 0.05 | 1.2 |
| T2 | 25% | (1, 2) | (5, 3) | 2 | 0.06 | 1.1 |
| T3 | 15% | (1, 2) | (5, 4.5) | 3 | 0.08 | 1.0 |
| T4 | 12% | (1, 5) | (3.5, 6) | 4 | 0.08 | 1.0 |
| T5 | 8% | (1, 5) | (4, 4) | 6 | 0.14 | 0.8 |
| T6 | 5% | (1, 2) | (5.5, 1) | 3 | 0.18 | 0.7 |
| New task (new-task experiments only) | 10% after episode 2000 | (1, 5) | (6, 5.5) | 2 | 0.12 | 0.9 |

### Walker model (`sim/world.py`, `simulate`)

- The start position is jittered uniformly by ±0.4 m and the via-point by N(0, 0.15²) m.
- Speed is the task mean times a lognormal(0, 0.08) factor, drawn once per episode.
- The walker heads for the via-point until it is within 0.8 m, then heads for the goal. It slows down linearly inside 0.8 m of its current target.
- Lateral deviation follows an AR(1) process, `lat ← 0.85·lat + 1.6·noise·N(0,1)` (m/s, perpendicular to the heading).

### Off-nominal episodes (`sim/world.py`, `simulate`)

Each calibration and test episode is off-nominal with probability ε. Training and σ-fitting episodes are always nominal.

- **Wrong destination (half of off-nominal episodes):** from a step drawn between 4 and 16 (1–4 s), the person heads straight to a different station chosen uniformly.
- **Abort (the other half):** from a step drawn between 8 and 24 (2–6 s), the person stops for 8 steps (2 s), then walks back to the start.

### Verifier (`sim/world.py`, `verify` and `verify_biased`; delay in `sim/run_experiments.py`)

Labels are flipped symmetrically with probability δ (default 0.05). Labels and trajectories reach the online update with a delay of D = 10 episodes. The biased checker additionally labels half of the wrong-destination episodes as correct.

### Predictors (`sim/predictors.py`)

- **k-NN:** k = 10 on the 8 observed positions (Euclidean distance). The prediction is the mean of the neighbours' futures, translated to the query's last position. The task-conditioned version searches only episodes of the same task and falls back to all episodes for an unseen task.
- **Constant velocity:** uses the velocity over the last 2 steps. The task-conditioned version walks at that speed straight to the assigned goal and stops 0.3 m short.
- **Score normalisation:** σ_t is the per-step RMS error on 1000 held-out nominal episodes.

### Calibration (`sim/calibration.py`, `sim/run_experiments.py`)

- Target miscoverage α = 0.05, step size η = 0.2. Pooled ACI uses the constant step η.
- O1–O3 use a decaying step per threshold, η_n = max(η, 1 · 20 / (20 + n)), where n counts that threshold's updates.
- **Nominal warm start (O1–O3):** per-task shrinkage w·q_task + (1 − w)·q_pool with w = n_T / (n_T + 50). A task with fewer than 5 calibration episodes uses the pooled quantile. O1 uses all calibration episodes; O2 and O3 use the verified-correct ones.
- **Off-nominal warm start (O3):** for each verified-incorrect calibration episode, take the smallest off-nominal threshold at which the union covers it (0 if the nominal tube already covers it). The starting threshold is the split-conformal quantile of these values, or 0 if there are fewer than 10 verified-incorrect calibration episodes.
- **Quantile rule:** split-conformal thresholds use the empirical quantile at level ⌈(n+1)(1−α)⌉/n with NumPy's `method="higher"` (`split_quantile`). For n ≥ 39 this picks one order statistic above the usual ⌈(n+1)(1−α)⌉-th smallest score, so it is slightly conservative; for 19 ≤ n ≤ 38 it matches. For n ≤ 18 the usual rule has no finite threshold, and the code returns the largest score. In a check over 6 seeds, using the usual order statistic changed coverage by at most 0.002 and mean area by at most 0.4 m² at ε = 0, and made no visible difference at ε = 10%.
- **v1 calibration (ablation, `calib="v1"`):** constant step η; O1 starts every task at the pooled quantile of all calibration episodes; O2 and O3 start at the pooled quantile of verified-correct episodes; O3's off-nominal threshold starts at the quantile of the raw motion-only scores of verified-incorrect episodes (not only what the nominal tube misses).
- Per seed: 3000 training, 1000 σ-fitting, 500 calibration and 4000 test episodes.

### Closed loop (`sim/closed_loop.py`)

- **Agents:** single-integrator robot with v_max = 1 m/s and radius 0.3 m; human radius 0.3 m. A collision is a true separation below 0.6 m. Humans do not react to the robot.
- **Task:** the robot crosses from (8.5, 7.5) to (8.5, 0.5), each jittered by ±0.3 m, over 31 moves (7.75 s). It counts as arrived within 0.25 m of the goal and then stays put. It plans against the single prediction and tubes issued at the end of the observation window.
- **Episodes:** every 4th test episode of each seed's stream (`--stride 4`), so 1000 episodes per seed. 10 seeds at ε ∈ {0, 10, 20}%.
- **Candidates:** 36 headings × speeds {0.3, 0.65, 1.0} m/s, plus stop, each held constant over an 8-step (2 s) lookahead. The robot replans every step.
- **Cost:** mean distance to the goal over the lookahead + 0.05 · speed². The lowest-cost feasible candidate is chosen.
- **Hard-tube rejection:** a candidate is rejected if any lookahead position comes within (tube radius + 0.6 m) of the tube centre at the matching time step. The 0.6 m is the robot-plus-human body clearance.
- **Safe-stop rule:** a candidate is also rejected if stopping at its next position would come within (tube radius + 0.6 m) of any hard tube at any later step of the prediction horizon.
- **Fallback:** if no candidate is feasible, the robot stops.
- **Methods and their tubes:**
  - *No tube:* a fixed 0.6 m tube around the task-conditioned point prediction, treated as hard, so with the body clearance the robot keeps 1.2 m from the prediction.
  - *MO / TC pooled ACI and O1:* one hard tube from the method's threshold.
  - *O3-hard:* both the nominal and the off-nominal tube are hard.
  - *O3-graded:* the nominal tube is hard. A move whose lookahead enters the off-nominal tube is limited to 0.3 m/s, unless it increases the distance to that tube's centre.
  - *O3-graded, blanket:* as O3-graded, but every move that enters the off-nominal tube is limited to 0.3 m/s.
- **Metrics:** collision rate (overall, nominal and off-nominal episodes); 5th-percentile minimum separation; progress, the fraction of the start-to-goal distance covered by the end of the horizon; freeze rate, the fraction of steps before arrival in which the robot is stopped.

## Citation

See `CITATION.cff`. A full reference will be added once the OpenReview page is public.

## License

MIT. See `LICENSE`.
