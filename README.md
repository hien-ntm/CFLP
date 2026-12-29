# SSCFLP Optimization Project

Implementation and benchmark comparison for the **Single-Source Capacitated Facility Location Problem (SSCFLP)** as specified in `problem_statement.pdf`.

## Implemented Methods

1. **Exact MILP (`src/milp_solver.py`)**: Google OR-Tools with the `SCIP` backend (handles floating-point costs directly), matching the binary formulation with linking constraints $x_{ij} \le y_i$.
2. **Greedy Heuristics (`src/greedy.py`)**:
   * **Greedy 1 (`greedy_1_value_ratio`, unchanged)**: Iteratively opens the facility maximizing `benefit / opening_cost` relative to a fixed worst-case per-customer cost baseline, packing unassigned customers by savings/demand density.
   * **Greedy 1 v2 (`greedy_1_v2_reassign`, comparison variant)**: Keeps the same `benefit / f_i` ranking (preferring `benefit > f_i`), but updates each assigned customer's baseline to its **current** assignment cost and allows assigned customers to migrate to newly opened facilities.
   * **Greedy 2 (`greedy_2_hard_customers`, unchanged)**: Sorts customers by descending demand (regret tie-break) and assigns each to the open or closed facility with the smallest incremental cost.
3. **Local Search — VND (`src/local_search.py`)**: Starts from each Greedy solution and applies steepest-descent moves with verified incremental $\Delta$-evaluation (including automatic closing of emptied facilities):
   * **Move 1 (`reassign`)**: Reassign one customer between open facilities.
   * **Move 2 (`close`)**: Close one open facility and reassign all its customers.
   * **Move 3 (`open`)**: Open one closed facility and migrate beneficial customers to it.
   * **Move 4 (`swap`)**: Close one open facility, open one closed facility, reassign its customers, and pull extra beneficial customers.
   * **Move 5 (`exchange`, extension beyond `problem_statement.pdf`)**: Pairwise customer exchange between two different open facilities. Enabled by default in the main benchmark; disable with `--no-exchange` for the 4-move ablation.
4. **Iterated Local Search (`src/ils.py`, `src/ils_experiment.py`, extension beyond `problem_statement.pdf`)**: Perturbs the incumbent by closing one random open facility, opening one random closed facility, and reassigning dropped customers (largest first, cheapest fit), then reruns 5-move VND. Accepts strictly improving solutions. Evaluated across 3 starts (`Greedy_1`, `Greedy_1_v2`, `Greedy_2`), 5 seeds (`42`–`46`), and 100 iterations.
5. **Feasibility Repair & Tight-Capacity Stress Test (`src/repair.py`, `src/stress_test.py`, extension beyond `problem_statement.pdf`)**: Repairs partial assignments left by a stuck greedy heuristic (direct placement → single-customer relocation → two-customer exchange), and evaluates failure rates before/after repair on 100 MILP-feasible random $8 \times 25$ instances per slack level (`1.05`, `1.10`, `1.20` × total demand).

## Dataset

All **37 standard OR-Library instances** (`cap41`–`cap44`, `cap51`, `cap61`–`cap64`, `cap71`–`cap74`, `cap81`–`cap84`, `cap91`–`cap94`, `cap101`–`cap104`, `cap111`–`cap114`, `cap121`–`cap124`, `cap131`–`cap134`) from: https://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html

> **Single-Source Feasibility & `capopt.txt` Note**:
> * **13 of the 37 instances are provably infeasible under single-source assignment** (`cap41`–`cap44`, `cap51`, `cap81`–`cap84`, `cap111`–`cap114`): the largest single customer has demand `12,912`, which strictly exceeds every facility's capacity (`5,000` in sets IV, VIII, XI and `10,000` in set V).
> * OR-Library's `capopt.txt` reports optimal values for the **multi-source** (fractional $x_{ij}$) CFLP, where demands can be split. Because this project solves the **single-source** (binary $x_{ij} \in \{0, 1\}$) SSCFLP, our exact OR-Tools SCIP MILP solution is the primary optimality baseline (`milp_gap_pct`), and `capopt.txt` is retained strictly for single-source vs. multi-source comparison.
> * Larger OR-Library files (`capa`, `capb`, `capc`) are out of scope.

## Report

The full write-up is available in [sscflp_report.pdf](sscflp_report.pdf) (LaTeX source in `sscflp_report.tex`).

## Quickstart & Full Reproduction
**Python requirement:** Python 3.12–3.14 (tested on Python 3.12.10; pinned `numpy==2.6.0` supports Python 3.12–3.15, and `ortools==9.15.6755` supports Python 3.12–3.14).

```bash
cd SSCFLP
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Optional: re-download all 37 standard OR-Library instances + capopt.txt
#    (already included in data/)
python3 -m src.download_data --data-dir data

# 2. Run all 10 unit tests (parser, validator, greedies, VND/exchange, ILS, repair, slack)
python3 -m unittest discover -s tests -v

# 3. Main 5-move benchmark (MILP + Greedy 1/1_v2/2 + LS with Move 5 exchange)
python3 -m src.benchmark --data-dir data --results-dir results --time-limit 120

# 4. 4-move ablation (without Move 5 exchange)
python3 -m src.benchmark --data-dir data --results-dir results/ablation_4move --time-limit 120 --no-exchange

# 5. Multi-seed ILS experiment (3 starts × 5 seeds × 100 iterations -> ils_runs.csv, ils_summary.csv)
python3 -m src.ils_experiment --data-dir data --results-dir results --iterations 100 --seeds 42 43 44 45 46

# 6. Tight-capacity stress test (100 MILP-feasible 8×25 instances per slack -> stress_test.csv)
python3 -m src.stress_test --results-dir results --target 100

# 7. Generate feasible-only summary CSVs, exchange ablation CSV, and charts
python3 -m src.analyze --results-dir results
```

## Project Structure

```text
SSCFLP/
├── data/                                    # OR-Library cap41–cap134 + capopt.txt
├── results/
│   ├── ablation_4move/                      # Output of --no-exchange 4-move ablation run
│   ├── figures/
│   │   ├── cost_breakdown.png               # Mean cost composition (24 feasible instances)
│   │   ├── greedy_vs_ls_improvement.png     # Local search improvement over initial greedy
│   │   ├── optimality_gap.png               # Two-panel linear gap chart (Greedy / LS+ILS)
│   │   └── runtime_comparison.png           # Average runtime comparison (log scale)
│   ├── ablation_exchange.csv                # 4-move vs. 5-move exchange ablation summary
│   ├── benchmark_results.csv                # Per-instance benchmark results (CSV)
│   ├── benchmark_results.json               # Per-instance benchmark results (JSON)
│   ├── ils_runs.csv                         # Per-run ILS outputs (360 rows: 24×3×5)
│   ├── ils_summary.csv                      # ILS mean/min/max gaps, optima, runtime per start
│   ├── stress_test.csv                      # Tight-capacity failure rates before/after repair
│   ├── summary_by_group.csv                 # Feasible-only metrics by problem set (numeric order)
│   └── summary_overall.csv                  # Feasible-only overall aggregated metrics (24/37)
├── src/
│   ├── __init__.py
│   ├── analyze.py                           # Summary tables, ablation CSV & matplotlib plots
│   ├── benchmark.py                         # Full 37-instance experiment runner -> CSV/JSON
│   ├── download_data.py                     # OR-Library downloader
│   ├── greedy.py                            # Greedy 1, Greedy 1 v2, and Greedy 2 heuristics
│   ├── ils.py                               # Iterated Local Search (perturb + VND)
│   ├── ils_experiment.py                    # 3-start, 5-seed ILS experiment runner
│   ├── instance.py                          # Data model, parser, feasibility & cost evaluator
│   ├── local_search.py                      # VND local search with Moves 1–5 & delta checks
│   ├── milp_solver.py                       # Exact MILP via OR-Tools SCIP
│   ├── repair.py                            # Feasibility repair for stuck greedy assignments
│   └── stress_test.py                       # Tight-capacity 8×25 stress test runner
├── tests/
│   ├── test_improvements.py                 # 5 tests for v2, exchange, ILS, repair, slack
│   └── test_sscflp.py                       # 5 tests for parser, validator, greedy, VND
├── .gitignore
├── problem_statement.pdf                    # Assignment specification (English)
├── HUST_logo.png                            # University logo used on the report cover page
├── README.md
├── requirements.txt
├── report.pdf                               # Compiled final report
└── report.tex                               # LaTeX source for the final report
```
