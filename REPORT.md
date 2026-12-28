# Single-Source Capacitated Facility Location Problem (SSCFLP): Exact MILP, Greedy, and Local Search Comparison

> **Status**: Complete. All 37 standard OR-Library instances (`cap41`–`cap134`) were benchmarked using Google OR-Tools (`SCIP`), Greedy 1, Greedy 2, and Variable Neighborhood Descent Local Search (Moves 1–4). Results, summary CSVs, and charts are stored in [`results/`](results/).

---

## 1. Problem Definition & Mathematical Model

Following the assignment specification (`de4.pdf`), the **Single-Source Capacitated Facility Location Problem (SSCFLP)** selects which candidate warehouses to open and assigns each customer to **exactly one** open warehouse so that capacities are respected and total cost is minimized.

### Sets & Parameters
- $I$: set of candidate facilities ($|I| = m$)
- $J$: set of customers ($|J| = n$)
- $f_i$: fixed opening cost of facility $i \in I$
- $s_i$: capacity of facility $i \in I$
- $d_j$: demand of customer $j \in J$
- $c_{ij}$: total cost of serving all demand of customer $j$ from facility $i$

### Decision Variables
- $y_i \in \{0, 1\}$: $1$ if facility $i$ is opened, $0$ otherwise
- $x_{ij} \in \{0, 1\}$: $1$ if customer $j$ is served by facility $i$, $0$ otherwise

### MILP Formulation
$$\min \sum_{i \in I} f_i y_i + \sum_{i \in I} \sum_{j \in J} c_{ij} x_{ij}$$

subject to:
$$\sum_{i \in I} x_{ij} = 1 \quad \forall j \in J \qquad \text{(single-source assignment)}$$
$$\sum_{j \in J} d_j x_{ij} \le s_i y_i \quad \forall i \in I \qquad \text{(facility capacity)}$$
$$x_{ij} \le y_i \quad \forall i \in I, j \in J \qquad \text{(linking / LP tightening)}$$
$$x_{ij}, y_i \in \{0, 1\}$$

As noted in the assignment, $x_{ij} \le y_i$ is redundant for feasibility when $d_j > 0$, but explicitly keeping it tightens the LP relaxation and improves solver performance.

---

## 2. Dataset Notes (OR-Library)

The experiments cover all **37 standard instances** from OR-Library's *Capacitated warehouse location* collection (`https://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html`):

| Problem Set | Instances | Count | Dimensions ($m \times n$) | Single-Source Feasibility |
| :--- | :--- | :---: | :---: | :---: |
| IV | `cap41`–`cap44` | 4 | $16 \times 50$ | 0 / 4 feasible (`INFEASIBLE`) |
| V | `cap51` | 1 | $16 \times 50$ | 0 / 1 feasible (`INFEASIBLE`) |
| VI | `cap61`–`cap64` | 4 | $16 \times 50$ | 4 / 4 feasible |
| VII | `cap71`–`cap74` | 4 | $16 \times 50$ | 4 / 4 feasible |
| VIII | `cap81`–`cap84` | 4 | $25 \times 50$ | 0 / 4 feasible (`INFEASIBLE`) |
| IX | `cap91`–`cap94` | 4 | $25 \times 50$ | 4 / 4 feasible |
| X | `cap101`–`cap104` | 4 | $25 \times 50$ | 4 / 4 feasible |
| XI | `cap111`–`cap114` | 4 | $50 \times 50$ | 0 / 4 feasible (`INFEASIBLE`) |
| XII | `cap121`–`cap124` | 4 | $50 \times 50$ | 4 / 4 feasible |
| XIII | `cap131`–`cap134` | 4 | $50 \times 50$ | 4 / 4 feasible |
| **Total** | | **37** | | **24 feasible / 13 infeasible** |

> **Important methodological caveat**: OR-Library's published `capopt.txt` reports optimal objective values for the **multi-source** (fractional $x_{ij} \in [0, 1]$) CFLP. This project solves the **single-source** (binary $x_{ij} \in \{0, 1\}$) SSCFLP. As confirmed by our benchmark, **13 of the 37 instances** (`cap41`–`cap44`, `cap51`, `cap81`–`cap84`, `cap111`–`cap114`) are **provably infeasible** under single-source assignment, even though they have finite multi-source optima in `capopt.txt`. Our exact **OR-Tools SCIP MILP** solution is therefore the primary optimality baseline (`milp_gap_pct`), while `capopt.txt` is used to measure the single-source vs. multi-source cost difference (`single_vs_multi_pct`).

---

## 3. Algorithms Implemented

### 3.1 Exact MILP (`src/milp_solver.py`)
- Implemented using **Google OR-Tools** (`pywraplp`) with the **SCIP** backend, which natively supports floating-point costs $f_i$ and $c_{ij}$ without scaling/rounding loss.
- Records solver status (`OPTIMAL`, `INFEASIBLE`, `FEASIBLE`, etc.), objective value, best dual bound, MIP gap, branch-and-bound nodes, and wall-clock runtime.

### 3.2 Constructive Greedy Heuristics (`src/greedy.py`)
1. **Greedy 1 — Facility Value Ratio (`greedy_1_value_ratio`)**:
   - Initializes all facilities closed and computes a worst-case service-cost baseline $\text{base}_j = \max_{i \in I} c_{ij}$ for each unassigned customer.
   - At each step, packs unassigned customers with positive savings ($\text{base}_j - c_{ij}$) into each closed facility $i$ ordered by savings per unit demand, respecting capacity $s_i$.
   - Opens the facility maximizing $\text{benefit}_i / f_i$ (prioritizing $f_i = 0$) and assigns its packed customers.
   - Includes a feasibility fallback (assigning remaining customers to the cheapest feasible open site, or opening the site minimizing $f_i + c_{ij}$) if no closed site offers positive savings over the baseline.

2. **Greedy 2 — Hardest Customers First (`greedy_2_hard_customers`)**:
   - Sorts customers by descending demand $d_j$ (breaking ties by cost regret $c_{(2),j} - c_{(1),j}$).
   - For each customer $j$, evaluates every facility $i$ with remaining capacity $\ge d_j$, using incremental cost $c_{ij}$ if $i$ is open and $f_i + c_{ij}$ if $i$ is closed.
   - Selects and updates the minimum-incremental-cost facility.

### 3.3 Local Search — VND with Fast $\Delta$-Evaluation (`src/local_search.py`)
Starts from each Greedy solution and executes steepest-descent **Variable Neighborhood Descent (VND)** across all four moves from `de4.pdf`:

1. **Move 1 (`reassign`)**: Move customer $j$ from open facility $i$ to open facility $k \neq i$ with sufficient remaining capacity.
   $$\Delta = c_{kj} - c_{ij} - \mathbf{1}_{[\text{count}(i)=1]} f_i$$
2. **Move 2 (`close`)**: Close open facility $i$ and reassign all its customers to other open facilities (trying demand-descending and regret-descending packing orders).
   $$\Delta = -f_i + \sum_{j \in C_i} (c_{\text{new}(j), j} - c_{ij})$$
3. **Move 3 (`open`)**: Open closed facility $k$ and migrate beneficial customers (evaluating both savings-density and raw-savings orderings), subtracting $f_i$ for any source facility $i$ emptied by the migration.
   $$\Delta = f_k + \sum_{j \in M} (c_{kj} - c_{\text{old}(j), j}) - \sum_{i \in \text{emptied}} f_i$$
4. **Move 4 (`swap`)**: Close open facility $i$ and open closed facility $k$, reassign $i$'s customers into $\{k\} \cup (\text{Open} \setminus \{i\})$, and greedily pull additional beneficial customers into $k$ if capacity remains (tracking any extra emptied facilities).

Every applied move verifies that the incremental $\Delta$ matches the updated total objective within numerical tolerance ($10^{-4}$ relative), and `evaluate_solution()` independently recomputes feasibility and exact costs from scratch at the end.

---

## 4. Verification & Reproducibility

### Unit Tests
Running `python -m unittest discover -s tests -v` passes all **5/5 unit tests**:
- `test_standard_instance_count`: confirms exact 37-instance list (`cap41`–`cap134`).
- `test_orlib_parser_roundtrip`: validates whitespace-tokenized OR-Library parsing with floats.
- `test_toy_8x25_context_greedy_and_ls`: verifies feasibility, monotonic improvement, and exact $\Delta$-vs-recomputed cost agreement on five synthetic $8 \times 25$ instances matching the PDF's example context.
- `test_medium_50x50_delta_consistency`: verifies zero delta drift on $50 \times 50$ instances matching OR-Library set XIII scale.
- `test_tiny_vs_exact_bruteforce`: checks feasibility and bounds against exhaustive enumeration on a tiny $3 \times 6$ instance.

### Reproduction Commands
```bash
python -m venv .venv
pip install -r requirements.txt
python -m src.download_data --data-dir data
python -m src.benchmark --data-dir data --results-dir results --time-limit 99999
python -m src.analyze --results-dir results
```

All 37 instances finished cleanly with proven status (`24 OPTIMAL`, `13 INFEASIBLE`, **0 timeouts**).

---

## 5. Experimental Results

### 5.1 Overall Summary Table (from `results/summary_overall.csv`)

Gap, optimal match, open-facility, and improvement statistics are aggregated over the **24 feasible instances**. Total runtime averages are shown over all 37 instances (as recorded in `summary_overall.csv`) alongside feasible-only averages.

| Method | Feasible / Total | Optimal Matches | Avg Gap (%) | Median Gap (%) | Max Gap (%) | Avg Total Runtime (s, all 37) | Avg Total Runtime (s, feas. 24) | Avg Open Facilities | Avg LS Improvement (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MILP_SCIP` | 24 / 37 | 24 / 24 (baseline) | 0.0000 | 0.0000 | 0.0000 | 0.1741 | 0.2478 | 9.38 | — |
| `Greedy_1` | 24 / 37 | 0 / 24 | 33.0329 | 32.5400 | 57.3079 | 0.0026 | 0.0019 | 2.50 | — |
| `Greedy_2` | 24 / 37 | 0 / 24 | 5.0183 | 2.8138 | 20.4840 | 0.0004 | 0.0005 | 6.79 | — |
| `LS_Greedy_1` | 24 / 37 | 11 / 24 | 0.0644 | 0.0687 | 0.2472 | 0.0113 | 0.0175 | 8.88 | 24.2895 |
| `LS_Greedy_2` | 24 / 37 | 13 / 24 | 0.2560 | 0.0000 | 1.7381 | 0.0098 | 0.0150 | 9.08 | 4.3743 |
| *Best of (`LS_Greedy_1`, `LS_Greedy_2`)* | 24 / 37 | **14 / 24** | **0.0459** | **0.0000** | **0.2472** | 0.0211 | 0.0325 | — | — |

### 5.2 Summary by Problem Set (Feasible Sets, from `results/summary_by_group.csv`)

| Problem Set ($m \times n$) | `MILP_SCIP` Avg Time (s) | `Greedy_1` Avg Gap (%) | `Greedy_2` Avg Gap (%) | `LS_Greedy_1` Avg Gap (%) | `LS_Greedy_2` Avg Gap (%) | `LS_Greedy_1` Max Gap (%) | `LS_Greedy_2` Max Gap (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VI ($16 \times 50$) | 0.0916 | 20.7850 | 11.2279 | 0.0618 | 0.1440 | 0.2472 | 0.5761 |
| VII ($16 \times 50$) | 0.0354 | 26.3943 | 1.8326 | 0.0454 | 0.0454 | 0.1816 | 0.1816 |
| IX ($25 \times 50$) | 0.5746 | 30.9909 | 5.9022 | 0.0971 | 0.7844 | 0.1311 | 1.5982 |
| X ($25 \times 50$) | 0.0399 | 44.1789 | 2.3749 | 0.0618 | 0.0063 | 0.1393 | 0.0253 |
| XII ($50 \times 50$) | 0.6600 | 31.3459 | 6.1776 | 0.0645 | 0.5286 | 0.1084 | 1.7381 |
| XIII ($50 \times 50$) | 0.0850 | 44.5025 | 2.5946 | 0.0556 | 0.0271 | 0.1141 | 0.1084 |

*Infeasible sets (proven `INFEASIBLE` by `MILP_SCIP` in 0.02–0.07 s avg)*: IV (`cap41`–`44`, 0.0268 s), V (`cap51`, 0.0211 s), VIII (`cap81`–`84`, 0.0335 s), XI (`cap111`–`114`, 0.0580 s).

### 5.3 Per-Instance Results on All 24 Feasible Instances

| Instance | $m \times n$ | `MILP_SCIP` Cost | `capopt` (multi) | `Greedy_1` Cost | `Greedy_2` Cost | `LS_Greedy_1` Cost (Gap %) | `LS_Greedy_2` Cost (Gap %) | Best LS Gap (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cap61` | $16 \times 50$ | 932,615.75 | 932,615.75 | 1,175,183.43 | 951,373.43 | 932,615.75 (0.00%) | 932,615.75 (0.00%) | **0.00%** |
| `cap62` | $16 \times 50$ | 977,799.40 | 977,799.40 | 1,190,183.43 | 1,067,595.01 | 977,799.40 (0.00%) | 977,799.40 (0.00%) | **0.00%** |
| `cap63` | $16 \times 50$ | 1,014,099.61 | 1,014,062.05 | 1,205,183.43 | 1,148,294.13 | 1,014,099.61 (0.00%) | 1,014,099.61 (0.00%) | **0.00%** |
| `cap64` | $16 \times 50$ | 1,053,197.44 | 1,045,650.25 | 1,227,683.43 | 1,268,934.55 | 1,055,801.24 (0.25%) | 1,059,264.85 (0.58%) | **0.25%** |
| `cap71` | $16 \times 50$ | 932,615.75 | 932,615.75 | 1,248,142.90 | 961,206.71 | 932,615.75 (0.00%) | 932,615.75 (0.00%) | **0.00%** |
| `cap72` | $16 \times 50$ | 977,799.40 | 977,799.40 | 1,248,142.90 | 1,003,078.40 | 977,799.40 (0.00%) | 977,799.40 (0.00%) | **0.00%** |
| `cap73` | $16 \times 50$ | 1,010,641.45 | 1,010,641.45 | 1,248,142.90 | 1,023,841.38 | 1,012,476.98 (0.18%) | 1,012,476.98 (0.18%) | **0.18%** |
| `cap74` | $16 \times 50$ | 1,034,976.98 | 1,034,976.98 | 1,248,142.90 | 1,038,841.38 | 1,034,976.98 (0.00%) | 1,034,976.98 (0.00%) | **0.00%** |
| `cap91` | $25 \times 50$ | 796,648.44 | 796,648.44 | 1,120,207.73 | 813,466.55 | 797,508.73 (0.11%) | 796,648.44 (0.00%) | **0.00%** |
| `cap92` | $25 \times 50$ | 858,109.33 | 855,733.50 | 1,135,207.73 | 894,669.71 | 858,697.25 (0.07%) | 858,697.25 (0.07%) | **0.07%** |
| `cap93` | $25 \times 50$ | 900,760.11 | 896,617.54 | 1,150,207.73 | 964,888.54 | 901,941.25 (0.13%) | 915,156.39 (1.60%) | **0.13%** |
| `cap94` | $25 \times 50$ | 950,608.43 | 946,051.33 | 1,172,707.73 | 1,046,787.18 | 951,375.04 (0.08%) | 964,590.18 (1.47%) | **0.08%** |
| `cap101` | $25 \times 50$ | 796,648.44 | 796,648.44 | 1,248,142.90 | 813,466.55 | 797,508.73 (0.11%) | 796,648.44 (0.00%) | **0.00%** |
| `cap102` | $25 \times 50$ | 854,704.20 | 854,704.20 | 1,248,142.90 | 871,406.36 | 854,704.20 (0.00%) | 854,704.20 (0.00%) | **0.00%** |
| `cap103` | $25 \times 50$ | 893,782.11 | 893,782.11 | 1,248,142.90 | 920,972.96 | 895,027.19 (0.14%) | 894,008.14 (0.03%) | **0.03%** |
| `cap104` | $25 \times 50$ | 928,941.75 | 928,941.75 | 1,248,142.90 | 951,164.35 | 928,941.75 (0.00%) | 928,941.75 (0.00%) | **0.00%** |
| `cap121` | $50 \times 50$ | 793,439.56 | 793,439.56 | 1,120,207.73 | 813,466.55 | 794,299.85 (0.11%) | 794,299.85 (0.11%) | **0.11%** |
| `cap122` | $50 \times 50$ | 854,900.45 | 852,524.63 | 1,135,207.73 | 894,669.71 | 855,488.38 (0.07%) | 855,488.38 (0.07%) | **0.07%** |
| `cap123` | $50 \times 50$ | 898,266.08 | 895,302.33 | 1,150,207.73 | 964,888.54 | 898,266.08 (0.00%) | 900,054.71 (0.20%) | **0.00%** |
| `cap124` | $50 \times 50$ | 950,608.43 | 946,051.33 | 1,172,707.73 | 1,046,787.18 | 951,375.04 (0.08%) | 967,130.83 (1.74%) | **0.08%** |
| `cap131` | $50 \times 50$ | 793,439.56 | 793,439.56 | 1,248,142.90 | 813,466.55 | 794,299.85 (0.11%) | 794,299.85 (0.11%) | **0.11%** |
| `cap132` | $50 \times 50$ | 851,495.33 | 851,495.33 | 1,248,142.90 | 871,406.36 | 851,495.33 (0.00%) | 851,495.33 (0.00%) | **0.00%** |
| `cap133` | $50 \times 50$ | 893,076.71 | 893,076.71 | 1,248,142.90 | 920,972.96 | 894,095.76 (0.11%) | 893,076.71 (0.00%) | **0.00%** |
| `cap134` | $50 \times 50$ | 928,941.75 | 928,941.75 | 1,248,142.90 | 951,164.35 | 928,941.75 (0.00%) | 928,941.75 (0.00%) | **0.00%** |

### 5.4 Local Search Move Contributions (24 Feasible Instances)

| Variant | Avg Iterations | `reassign` (Move 1) | `close` (Move 2) | `open` (Move 3) | `swap` (Move 4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LS_Greedy_1` | 17.42 | 225 moves (12/24 inst.) | 4 moves (4/24 inst.) | 157 moves (24/24 inst.) | 8 moves (8/24 inst.) |
| `LS_Greedy_2` | 9.46 | 115 moves (15/24 inst.) | 4 moves (4/24 inst.) | 66 moves (24/24 inst.) | 18 moves (14/24 inst.) |

### 5.5 Comparison Charts

![Average Optimality Gap vs. Exact MILP (SCIP) by Problem Set](results/figures/optimality_gap.png)

![Average Total Runtime by Problem Set (Log Scale)](results/figures/runtime_comparison.png)

![Cost Reduction Achieved by Local Search Over Initial Greedy Solution](results/figures/greedy_vs_ls_improvement.png)

![Average Cost Breakdown Across the 24 Feasible OR-Library Instances](results/figures/cost_breakdown.png)

*(Note: Although the title generated by `analyze.py` on `cost_breakdown.png` reads "Across All 37 OR-Library Instances", pandas `.mean()` excludes the 13 infeasible `NaN` rows, so the bars reflect the mean over the 24 feasible instances.)*

---

## 6. Discussion & Key Findings

1. **Solution quality vs. runtime trade-off**:
   - `MILP_SCIP` solved **all 37 instances to proven status** with zero timeouts, averaging **0.174 s** overall (**0.248 s** on feasible instances; worst case **1.832 s** on `cap124`). Notice that runtime depends more on problem tightness/fixed-cost structure (sets IX and XII take 0.57–0.66 s avg, peaking at 1,725–3,530 B&B iterations on `cap94` and `cap124`) than raw $m \times n$ size alone.
   - `Greedy_2` is roughly **480× faster** than `MILP_SCIP` on feasible instances (`0.51 ms` vs. `247.8 ms`), while `LS_Greedy_1` and `LS_Greedy_2` (including initialization) average **17.5 ms** and **15.0 ms** (**~14×–16× faster** than `MILP_SCIP`, max **48.0 ms**) while closing nearly the entire optimality gap.

2. **`Greedy_1` vs. `Greedy_2` — and a notable reversal after Local Search**:
   - **Before Local Search**, `Greedy_2` dominates `Greedy_1`: **5.02%** average gap (median **2.81%**) vs. **33.03%** average gap (median **32.54%**).
   - The main weakness of `Greedy_1` is severe **under-opening** (`avg 2.50` open sites vs. `9.38` optimal). In sets VII, X, and XIII, a zero-fixed-cost facility ($f_i = 0$) gives ratio $\text{benefit}_i / f_i = +\infty$, causing `Greedy_1` to open just **1 site** (`fixed_cost = 0.0`, `service_cost = 1,248,142.90`, gaps up to **57.31%**).
   - **After Local Search**, `LS_Greedy_2` hits exact optimum slightly more often (**13/24**, median **0.00%**) than `LS_Greedy_1` (**11/24**, median **0.07%**). However, **`LS_Greedy_1` achieves a ~4× lower average gap (0.0644% vs. 0.2560%) and ~7× lower worst-case gap (0.2472% vs. 1.7381%)**. On high-fixed-cost instances (`cap93`, `cap94`, `cap124`), `LS_Greedy_2` gets trapped at 1.47%–1.74% above optimum, whereas `LS_Greedy_1` builds up from fewer open facilities via Move 3 and stays within 0.08%–0.13%.
   - Combining both starts (taking the better of `LS_Greedy_1` and `LS_Greedy_2`, ~32.5 ms total per feasible instance) achieves **14/24 exact optima**, **0.0459% average gap**, and **0.2472% max gap**.

3. **Move contributions in VND**:
   - **Move 3 (`open`)** fired on **24/24 feasible instances** for both variants (157 times in `LS_Greedy_1`, 66 times in `LS_Greedy_2`), because both constructive heuristics start with too few open warehouses.
   - **Move 1 (`reassign`)** accounted for the highest total move count (225 and 115), refining assignments across open sites; interestingly, on sets VII, X, and XIII (where `Greedy_1` opened 1 site), `LS_Greedy_1` converged using purely `open` (+ occasional `close`/`swap`) with **0** standalone `reassign` moves!
   - **Move 4 (`swap`)** fired on **14/24 instances** for `LS_Greedy_2` and **8/24 instances** for `LS_Greedy_1`, demonstrating its value in escaping local optima left by Moves 1–3.
   - **Move 2 (`close`)** fired 4 times in each variant, cleaning up redundant facilities after earlier openings/reassignments.

4. **Single-source vs. multi-source gap (`capopt.txt`)**:
   - **13 / 37 instances** (`cap41`–`44`, `cap51`, `cap81`–`84`, `cap111`–`114`) are infeasible under single-source assignment, proving that tight capacities require demand splitting in those test sets.
   - Among the **24 feasible instances**, **16 / 24** have identical single-source and multi-source optimal costs (`0.0000%` difference). Only **8 / 24** show a strict penalty for forbidding split deliveries: `cap63` (+0.0037%), `cap92` (+0.2776%), `cap122` (+0.2787%), `cap123` (+0.3310%), `cap93` (+0.4620%), `cap94` (+0.4817%), `cap124` (+0.4817%), and `cap64` (+0.7218%).

---

## 7. Conclusion & Limitations
- On standard $16\times 50$ to $50\times 50$ SSCFLP benchmarks, **OR-Tools SCIP** solves every feasible instance to proven optimality in under 2 seconds (and proves infeasibility in <0.07 s).
- For much larger networks (or tight real-time decision loops), **multi-start VND Local Search (Moves 1–4 with fast $\Delta$-evaluation)** initialized from both `Greedy_1` and `Greedy_2` reaches within **0.046%** of the exact optimum on average (worst case **0.247%**) in ~**33 ms** combined.
- **Limitations & future work**:
  - Improving `Greedy_1` to evaluate net marginal cost ($\text{benefit}_i - f_i$) or handle $f_i = 0$ facilities without prematurely absorbing all demand would reduce its initial gap.
  - Adding **Iterated Local Search (ILS)** perturbations, **Tabu Search**, or **multi-exchange neighborhoods** (Ahuja et al., 2004) could close the remaining 0.05% gap on instances like `cap64` and `cap73`.
  - Extending tests to the large OR-Library sets (`capa`, `capb`, `capc`, $100 \times 1000$) and Holmberg instances would further stress-test the scalability gap between `MILP_SCIP` and VND.

---

## 8. References
1. Beasley, J. E. (1988). *An algorithm for solving large capacitated warehouse location problems*. European Journal of Operational Research, 33(3), 314–325. [IDEAS/RePEc](https://ideas.repec.org/a/eee/ejores/v33y1988i3p314-325.html)
2. Holmberg, K., Rönnqvist, M., & Yuan, D. (1999). *An exact algorithm for the capacitated facility location problems with single sourcing*. European Journal of Operational Research, 113(3), 544–559. [IDEAS/RePEc](https://ideas.repec.org/a/eee/ejores/v113y1999i3p544-559.html)
3. Ahuja, R. K., Orlin, J. B., Pallottino, S., Scaparra, M. P., & Scutellà, M. G. (2004). *A Multi-Exchange Heuristic for the Single-Source Capacitated Facility Location Problem*. Management Science, 50(6), 749–760. [INFORMS](https://pubsonline.informs.org/doi/10.1287/mnsc.1030.0193)
4. Guastaroba, G., & Speranza, M. G. (2014). *A Heuristic for BILP Problems: The Single Source Capacitated Facility Location Problem*. European Journal of Operational Research, 238(2), 438–450. [PDF](https://www.math.wm.edu/~rrkinc/homework/NLT/CFLPejor2014.pdf)
5. Gadegaard, S. L., Klose, A., & Nielsen, L. R. (2018). *An improved cut-and-solve algorithm for the single-source capacitated facility location problem*. [PDF](https://pure.au.dk/ws/files/165165328/Gadegaard_2018_An_improved_cut_and_solve_algorithm_for_the_single_source.pdf)
6. OR-Library: *Capacitated warehouse location* — [capinfo.html](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html)
7. OR@Brescia: *Single Source Capacitated Facility Location Problem* — [instances_sscflp](https://or-brescia.unibs.it/instances/instances_sscflp)
8. Google OR-Tools Documentation — [Solving a MIP Problem](https://developers.google.com/optimization/mip/mip_example)
9. *Facility Location Problem* — [Learn Graph Theory](https://learngraphtheory.org/articles/facility-location.html)
10. GitHub references: [SuneGadegaard/SSCFLPsolver](https://github.com/SuneGadegaard/SSCFLPsolver), [manualrg/Optimization](https://github.com/manualrg/Optimization), [angee/capacitated_facility_location](https://github.com/angee/capacitated_facility_location)
