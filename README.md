# Multi-Regime Queueing System Design under Service-Level Agreements

Code, data and results of the paper

> V. Blanco, M. Martínez-Antón and J. Puerto. *Multi-Regime Queueing System Design under Service-Level Agreements: An Exponential Cone Optimization Approach.*

Preprint: [arXiv:2602.16021](https://arxiv.org/abs/2602.16021) (under the title *Exponential Conic Optimization for Multi-Regime Service System Design under Congestion and Tail-Risk Control*).

The online supplement of the paper, with the performance profiles and boxplots by borough, the results of each instance and the additional results of the case study, is [`supplement/online_appendix.pdf`](supplement/online_appendix.pdf).

## Contents

| Folder | Contents |
|---|---|
| `data/` | NYC EMS incidents, January 2024 to August 2025 (NYC Open Data). See [`data/README.md`](data/README.md). |
| `src/` | Code: instances, compact formulation, decomposition, reference values, case study and figures. |
| `results/` | Raw results of the runs reported in the paper, the table of results by instance (`instances_table.csv`, `instances_table.tex`) and `summary.txt` with the numbers quoted in the text. |
| `figures/` | Figures of the paper and of the online supplement. |
| `supplement/` | Online supplement (`online_appendix.pdf` and its LaTeX source). |

### Code (`src/`)

- `SLA_lib2.py`: builds the instances from the EMS data (demand points, travel times $t_a$, thresholds $t^\star_a$, arrival rates, regime proportions $\pi_r$ and conflict edges).
- `common.py`: observation windows, service-level profiles $(\beta,\alpha,\psi)$, the convex capacity problem solved with Mosek, and the threshold used for the reference values.
- `hetero.py`: compact formulation (Mosek), decomposition with optimality cuts (master problems with Gurobi or HiGHS, subproblems with Mosek).
- `run_benchmark.py`: 168 instances (4 boroughs × 7 windows × 6 profiles) with the compact formulation, the decomposition and the reference value.
- `run_gurobi.py`: decomposition with Gurobi master problems and Mosek subproblems, and reference values with Mosek. It merges its results with those of the compact formulation into `results/benchmark.jsonl`.
- `harder_instances.py`, `harder_summary.py`: test with different confidence levels and more conflicts, and its summary.
- `make_boxplots_table.py`, `make_figures.py`: table of results by instance, summary and first version of the figures.
- `make_paper_figures.py`: final figures of the results in the paper and all the figures of the supplement.
- `case_study_year.py`: full-year case study (historical benchmark, optimized design and budget-matched baselines).
- `coverage_cost.py`: cost of the case study by coverage level, and sensitivity of the 24 designs to $\kappa$.
- `held_out_test.py`: test of the guarantees on held-out calls with the response time until the arrival of the ambulance.
- `held_out_test_bounds.py`: the same test with and without the CVaR constraint, for the bounds $C_r\le 1$ and $C_r\le\Lambda_r/\mu_r$ on the probability of waiting.

Two incidents are in conflict if they occur in the same dispatch area within one minute of each other. The test with more conflicts also uses 5, 15 and 60 minutes.

## Requirements

Python 3.10 or later with the packages of `requirements.txt`, and licenses of [Mosek](https://www.mosek.com) and [Gurobi](https://www.gurobi.com) (free academic licenses are available; the size-limited license installed with `pip install gurobipy` is not enough).

```
python3 -m pip install -r requirements.txt
```

## Reproducing the results

From this folder:

```
./run.sh check          # packages, licenses and data, and 6 small instances (about one minute)
./run.sh benchmark      # compact formulation, 168 instances, one hour limit each (about 1.5 days)
./run.sh decomposition  # decomposition and reference values, 168 instances (a few minutes)
./run.sh case_study     # results/case_study_year.csv, coverage_cost.csv and kappa_sensitivity.csv
./run.sh held_out       # results/held_out_test.csv and results/held_out_test_bounds.csv
./run.sh harder         # different confidence levels and more conflicts (decomposition in minutes, compact formulation in about 11 hours)
./run.sh figures        # figures, table and summary from results/, written to output/
```

The benchmark, the decomposition and the test with more conflicts are resumable: if a run stops, the same command continues with the missing instances. The time limit counts computing time only, so a sleep of the computer does not affect the results.

### Settings of the reported runs

Mac Studio with Apple M1 Max (10 cores) and 64 GB RAM, one instance at a time, default number of threads of Mosek and Gurobi, relative optimality tolerance of 1% and a limit of one hour per method and instance. Mosek 11.0.29, Gurobi 13.0.3, Python 3.13. The exact settings of each run are in `results/*_settings.json`.

### Results files

- `results/benchmark_first_run.jsonl`: first run, with the compact formulation (`C_*`) used in the paper. Its decomposition (`B_*`, master problems with HiGHS and subproblems with SciPy) and its variant with singleton inequalities (`S_*`) are not reported in the paper.
- `results/benchmark_decomposition.jsonl`: decomposition reported in the paper (`G_*`, Gurobi masters and Mosek subproblems) and reference values (`exact`, Mosek).
- `results/benchmark.jsonl`: both merged, as used for the figures and the table: compact (`C_*`), decomposition (`B_*`), reference value (`exact`).
- `results/case_study_year.csv`: one line per borough, profile and design. `cost` is the change in cost and `cong` the change in the mean utilization, both in % with respect to the historical benchmark, `soj` is the expected time in the system in minutes, and `sla` and `tail` say whether the SLAs and the CVaR constraint are active in the optimized design.
- `results/coverage_cost.csv` and `results/kappa_sensitivity.csv`: cost, expected time in the system (`soj`) and mean utilization (`util`) by coverage level $\beta$, and for the designs of the case study with other values of $\kappa$.
- `results/held_out_test_bounds.csv`: one line per borough, profile and use of the CVaR constraint (`cvar`), for the bounds $C_r\le 1$ (`one_*`) and $C_r\le\Lambda_r/\mu_r$ (`rho_*`): number of ambulances before and after rounding up (`fleet`, `ambulances`), CVaR observed in the calls of 2025 (`cvar_obs`, in minutes), whether the SLAs and the CVaR bound `Gamma` hold in these calls (`sla_ok`, `cvar_ok`, also for the designs without the CVaR constraint), largest proportion of late calls in a ZIP code (`max_violation`) and mean wait in minutes (`mean_wait`). `exact_ambulances` is the smallest fleet given by the exact M/M/m formula.
- `results/harder_decomposition.jsonl` and `results/harder_compact.jsonl`: test with different confidence levels and more conflicts, one line per instance, for the decomposition (`G_*`) and the compact formulation (`C_*`). `minutes` is the time within which two incidents of the same area conflict, `edges` the number of conflicts, `compatible` the size of the largest conflict-free subset, `k` the number of incidents to protect, `viol` the largest violation of a constraint by the solution of the decomposition, and `load` the load of the computer at the start. `results/harder_comparison.csv` has both methods in the 144 common instances, and `results/harder_summary.txt` the summary. Other processes were running on the computer during this test.

In the benchmark files, for each method: `status` (optimal within 1%, limit or infeasible), `time` (seconds), `ub` (best objective value), `lb` (lower bound) and, for the decomposition, `it` (iterations) and `tM` (time in the master problems). One instance (Bronx, peak, BAL) is infeasible.

Rerunning `case_study_year.py` with the current code (Mosek for the convex problems) reproduces `results/case_study_year.csv`, which was computed with SciPy, up to relative differences of $10^{-4}$.

## License

The code is released under the MIT License (see `LICENSE`). The data are published by the City of New York under the NYC Open Data Terms of Use.
