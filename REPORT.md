# Single-Source Capacitated Facility Location Problem (SSCFLP): Exact MILP, Greedy, and Local Search Comparison

> **Status**: Implementation and unit tests are complete. Outbound network access to PyPI (`ortools`, `numpy`, `pandas`, `matplotlib`) and OR-Library (`people.brunel.ac.uk`) was unavailable inside the sandbox VM, so Section 5 (Experimental Results) contains clearly marked placeholders ready to be populated once `src.download_data`, `src.benchmark`, and `src.analyze` are executed.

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

The experiments target all **37 standard instances** from OR-Library's *Capacitated warehouse location* collection (`https://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html`):

| Problem Set | Instances | Count | Dimensions ($m \times n$) |
| :--- | :--- | :---: | :---: |
| IV | `cap41`–`cap44` | 4 | $16 \times 50$ |
| V | `cap51` | 1 | $16 \times 50$ |
| VI | `cap61`–`cap64` | 4 | $16 \times 50$ |
| VII | `cap71`–`cap74` | 4 | $16 \times 50$ |
| VIII | `cap81`–`cap84` | 4 | $25 \times 50$ |
| IX | `cap91`–`cap94` | 4 | $25 \times 50$ |
| X | `cap101`–`cap104` | 4 | $25 \times 50$ |
| XI | `cap111`–`cap114` | 4 | $50 \times 50$ |
| XII | `cap121`–`cap124` | 4 | $50 \times 50$ |
| XIII | `cap131`–`cap134` | 4 | $50 \times 50$ |
| **Total** | | **37** | |

> **Important methodological caveat**: OR-Library's published `capopt.txt` reports optimal objective values for the **multi-source** (fractional $x_{ij} \in [0, 1]$) CFLP. This project solves the **single-source** (binary $x_{ij} \in \{0, 1\}$) SSCFLP, whose true optimum is $\ge$ the multi-source optimum. Therefore, our exact **OR-Tools SCIP MILP** solution serves as the primary optimality baseline (`milp_gap_pct`). `capopt.txt` is retained strictly to measure the single-source vs. multi-source cost difference (`single_vs_multi_pct`).

---

## 3. Algorithms Implemented

### 3.1 Exact MILP (`src/milp_solver.py`)
- Implemented using **Google OR-Tools** (`pywraplp`) with the **SCIP** backend, which natively supports floating-point costs $f_i$ and $c_{ij}$ without scaling/rounding loss.
- Records solver status (`OPTIMAL`, `FEASIBLE`, etc.), objective value, best dual bound, MIP gap, branch-and-bound nodes, and wall-clock runtime.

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

### Unit Tests (Verified in Sandbox)
Running `python3 -m unittest discover -s tests -v` passes all 5 unit tests (0.078s):
- `test_standard_instance_count`: confirms exact 37-instance list (`cap41`–`cap134`).
- `test_orlib_parser_roundtrip`: validates whitespace-tokenized OR-Library parsing with floats.
- `test_toy_8x25_context_greedy_and_ls`: tests Greedy 1, Greedy 2, and Local Search (Moves 1–4) on five $8 \times 25$ synthetic instances matching the PDF's example context, confirming feasibility, monotonic improvement, and exact $\Delta$-vs-recomputed cost agreement.
- `test_medium_50x50_delta_consistency`: verifies zero delta drift on $50 \times 50$ instances matching OR-Library set XIII scale.
- `test_tiny_vs_exact_bruteforce`: checks feasibility and bounds against exhaustive enumeration on a tiny $3 \times 6$ instance.

### Running the Full 37-Instance Benchmark
```bash
pip install -r requirements.txt
python3 -m src.download_data --data-dir data
python3 -m src.benchmark --data-dir data --results-dir results --time-limit 120
python3 -m src.analyze --results-dir results
```

---

## 5. Experimental Results *(To Be Populated After Running Benchmark)*

### 5.1 Overall Summary Table
Generated automatically in `results/summary_overall.csv`:

| Method | Feasible | Optimal Matches | Avg Gap (%) | Median Gap (%) | Max Gap (%) | Avg Total Runtime (s) | Avg Open Facilities | Avg LS Improvement (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MILP_SCIP` | TBD / 37 | 37 (baseline) | 0.00 | 0.00 | 0.00 | TBD | TBD | — |
| `Greedy_1` | TBD / 37 | TBD | TBD | TBD | TBD | TBD | TBD | — |
| `Greedy_2` | TBD / 37 | TBD | TBD | TBD | TBD | TBD | TBD | — |
| `LS_Greedy_1` | TBD / 37 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `LS_Greedy_2` | TBD / 37 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

### 5.2 Comparison Charts
Generated automatically in `results/figures/` by `python3 -m src.analyze`:
- `results/figures/optimality_gap.png` — Average optimality gap vs. `MILP_SCIP` by problem set.
- `results/figures/runtime_comparison.png` — Mean total runtime by problem set (log scale).
- `results/figures/greedy_vs_ls_improvement.png` — Per-instance cost reduction from Greedy → Local Search.
- `results/figures/cost_breakdown.png` — Mean fixed opening cost vs. service cost breakdown.

---

## 6. Key Discussion Points to Analyze Once Results Are Generated
1. **Solution quality vs. runtime trade-off**: Compare `MILP_SCIP` solve times on $16 \times 50$ vs. $50 \times 50$ instances against sub-second Greedy + VND runtimes.
2. **Greedy 1 vs. Greedy 2 starting quality**: Compare whether facility-centric ratio selection or demand-descending customer insertion produces better initial solutions and better post-LS local optima.
3. **Move contribution analysis**: Inspect `moves_reassign`, `moves_close`, `moves_open`, and `moves_swap` in `results/benchmark_results.csv` to quantify how much Moves 3 and 4 escape local minima left by Moves 1–2.
4. **Single-source vs. multi-source gap**: Inspect `single_vs_multi_pct` against `capopt.txt` to observe the cost of enforcing single-source assignments.

---

## 7. References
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
