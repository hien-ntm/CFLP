"""Run multi-seed Iterated Local Search (ILS) experiments on feasible OR-Library instances."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .greedy import (
    greedy_1_v2_reassign,
    greedy_1_value_ratio,
    greedy_2_hard_customers,
)
from .ils import iterated_local_search
from .instance import instance_group, parse_orlib_cap_file

STARTS = {
    "Greedy_1": greedy_1_value_ratio,
    "Greedy_1_v2": greedy_1_v2_reassign,
    "Greedy_2": greedy_2_hard_customers,
}
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def _load_milp_feasible(benchmark_csv: Path) -> dict[str, float]:
    """Read feasible MILP_SCIP reference costs from benchmark_results.csv."""
    if not benchmark_csv.exists():
        raise FileNotFoundError(
            f"Missing {benchmark_csv}. Run `python -m src.benchmark --results-dir results` first."
        )
    milp_costs: dict[str, float] = {}
    with benchmark_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] == "MILP_SCIP" and row["feasible"].strip().lower() == "true":
                milp_costs[row["instance"]] = float(row["total_cost"])
    return milp_costs


def run_ils_experiment(
    data_dir: str | Path = "data",
    results_dir: str | Path = "results",
    iterations: int = 100,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    data_path = Path(data_dir)
    out_path = Path(results_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    milp_costs = _load_milp_feasible(out_path / "benchmark_results.csv")
    print(
        f"Running ILS on {len(milp_costs)} feasible instances × {len(STARTS)} starts "
        f"× {len(seeds)} seeds ({iterations} iterations, Move 5 exchange enabled)..."
    )

    run_rows: list[dict[str, object]] = []
    for name, milp_cost in milp_costs.items():
        inst = parse_orlib_cap_file(data_path / f"{name}.txt", name=name)
        group = instance_group(name)
        for start_name, greedy_fn in STARTS.items():
            init_sol = greedy_fn(inst)
            for seed in seeds:
                sol = iterated_local_search(
                    inst,
                    init_sol,
                    iterations=iterations,
                    seed=seed,
                    use_exchange=True,
                    method_name=f"ILS_{start_name}",
                )
                gap_pct = (sol.total_cost - milp_cost) / milp_cost * 100.0
                run_rows.append(
                    {
                        "instance": name,
                        "group": group,
                        "start": start_name,
                        "seed": seed,
                        "total_cost": round(sol.total_cost, 4),
                        "milp_gap_pct": round(gap_pct, 4),
                        "num_open": sol.num_open,
                        "runtime_sec": round(sol.runtime_sec, 6),
                    }
                )
        print(f"  Completed {name}")

    runs_file = out_path / "ils_runs.csv"
    with runs_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "instance",
                "group",
                "start",
                "seed",
                "total_cost",
                "milp_gap_pct",
                "num_open",
                "runtime_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(run_rows)

    # Aggregate per start across seeds (never reporting only the best seed)
    by_start_seed: dict[str, dict[int, list[dict[str, object]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in run_rows:
        by_start_seed[str(row["start"])][int(row["seed"])].append(row)

    summary_rows: list[dict[str, object]] = []
    for start_name in STARTS:
        seed_avg_gaps: list[float] = []
        seed_max_gaps: list[float] = []
        seed_optima: list[int] = []
        all_runtimes: list[float] = []
        for seed in seeds:
            s_rows = by_start_seed[start_name][seed]
            gaps = [float(r["milp_gap_pct"]) for r in s_rows]
            seed_avg_gaps.append(sum(gaps) / len(gaps))
            seed_max_gaps.append(max(gaps))
            seed_optima.append(sum(1 for g in gaps if abs(g) <= 1e-4))
            all_runtimes.extend(float(r["runtime_sec"]) for r in s_rows)

        summary_rows.append(
            {
                "start": start_name,
                "num_instances": len(milp_costs),
                "num_seeds": len(seeds),
                "iterations": iterations,
                "avg_gap_mean_pct": round(sum(seed_avg_gaps) / len(seed_avg_gaps), 4),
                "avg_gap_min_pct": round(min(seed_avg_gaps), 4),
                "avg_gap_max_pct": round(max(seed_avg_gaps), 4),
                "max_gap_mean_pct": round(sum(seed_max_gaps) / len(seed_max_gaps), 4),
                "optima_per_seed_mean": round(sum(seed_optima) / len(seed_optima), 2),
                "optima_per_seed_min": min(seed_optima),
                "optima_per_seed_max": max(seed_optima),
                "mean_runtime_sec": round(sum(all_runtimes) / len(all_runtimes), 6),
            }
        )

    summary_file = out_path / "ils_summary.csv"
    with summary_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved {len(run_rows)} rows to {runs_file} and summary to {summary_file}")
    for row in summary_rows:
        print(
            f"  {row['start']:<12}: mean_avg_gap={row['avg_gap_mean_pct']:.4f}% "
            f"[{row['avg_gap_min_pct']:.4f}%, {row['avg_gap_max_pct']:.4f}%], "
            f"optima/seed={row['optima_per_seed_min']}-{row['optima_per_seed_max']} "
            f"(mean {row['optima_per_seed_mean']:.2f}), "
            f"mean_time={row['mean_runtime_sec']:.3f}s"
        )
    return run_rows, summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-seed ILS experiment on feasible instances.")
    parser.add_argument("--data-dir", default="data", help="Directory containing cap*.txt files.")
    parser.add_argument("--results-dir", default="results", help="Directory containing benchmark_results.csv.")
    parser.add_argument("--iterations", type=int, default=100, help="ILS perturbation iterations per run.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds to run (default: 42 43 44 45 46).",
    )
    args = parser.parse_args()
    run_ils_experiment(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        iterations=args.iterations,
        seeds=tuple(args.seeds),
    )


if __name__ == "__main__":
    main()
