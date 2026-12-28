# SSCFLP Optimization Project

Implementation and benchmark comparison for the **Single-Source Capacitated Facility Location Problem (SSCFLP)** as specified in `de4.pdf`.

## Implemented Methods
1. **Exact MILP (`src/milp_solver.py`)**: Google OR-Tools with the `SCIP` backend (handles floating-point costs directly), matching the binary formulation with linking constraints $x_{ij} \le y_i$.
2. **Greedy Heuristics (`src/greedy.py`)**:
   - **Greedy 1**: Iteratively opens the facility maximizing `benefit / opening_cost` (service-cost savings packed by savings/demand density relative to a worst-case per-customer cost baseline).
   - **Greedy 2**: Sorts customers by descending demand (regret tie-break) and assigns each to the open or closed facility with the smallest incremental cost.
3. **Local Search — VND (`src/local_search.py`)**: Starts from each Greedy solution and applies steepest-descent moves with verified incremental $\Delta$-evaluation (including automatic closing of emptied facilities):
   - **Move 1**: Reassign one customer between open facilities.
   - **Move 2**: Close one open facility and reassign all its customers.
   - **Move 3**: Open one closed facility and migrate beneficial customers to it.
   - **Move 4**: Swap (close one open facility, open one closed facility, reassign customers, plus pull extra beneficial customers).

## Dataset
All **37 standard OR-Library instances** (`cap41`–`cap44`, `cap51`, `cap61`–`cap64`, `cap71`–`cap74`, `cap81`–`cap84`, `cap91`–`cap94`, `cap101`–`cap104`, `cap111`–`cap114`, `cap121`–`cap124`, `cap131`–`cap134`) from:
https://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html

> **Important Note**: OR-Library's `capopt.txt` contains optimal values for the **multi-source** (fractional $x_{ij}$) CFLP. Because this assignment solves the **single-source** (binary $x_{ij} \in \{0, 1\}$) SSCFLP, our exact OR-Tools SCIP MILP solution is the primary optimality baseline (`milp_gap_pct`). `capopt.txt` is recorded purely for single-source vs. multi-source context.

## Quickstart

```bash
cd CFLP
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Download all 37 standard OR-Library instances + capopt.txt
python3 -m src.download_data --data-dir data

# 2. Run unit tests (verify parser, validator, greedy, local search, delta accuracy)
python3 -m unittest discover -s tests -v

# 3. Run full benchmark (exact MILP + Greedy 1/2 + Local Search on both)
python3 -m src.benchmark --data-dir data --results-dir results --time-limit 120

# 4. Generate summary CSV tables and comparison charts (PNG)
python3 -m src.analyze --results-dir results
```

## Project Structure
```
CFLP/
├── data/                 # Downloaded OR-Library cap41–cap134 + capopt.txt
├── src/
│   ├── instance.py       # Data model, parser, feasibility & cost evaluator
│   ├── download_data.py  # OR-Library downloader
│   ├── milp_solver.py    # Exact MILP via OR-Tools SCIP
│   ├── greedy.py         # Greedy 1 & Greedy 2 heuristics
│   ├── local_search.py   # VND local search with Moves 1–4 & delta evaluation
│   ├── benchmark.py      # Full 37-instance experiment runner -> CSV/JSON
│   └── analyze.py        # Summary tables & matplotlib visualizations
├── tests/
│   └── test_sscflp.py    # Unit tests (no external packages required)
├── results/              # Benchmark CSV/JSON outputs and figures/
├── requirements.txt
└── REPORT.md             # English report template ready for benchmark results
```
