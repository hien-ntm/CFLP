"""Run full benchmark suite across all 37 standard OR-Library SSCFLP instances."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .greedy import (
    greedy_1_v2_reassign,
    greedy_1_value_ratio,
    greedy_2_hard_customers,
)
from .instance import (
    SSCFLPSolution,
    instance_group,
    parse_capopt,
    parse_orlib_cap_file,
    standard_instance_names,
)
from .local_search import local_search
from .milp_solver import solve_milp_scip


def _gap_pct(cost: float, ref: float | None) -> float | None:
    if ref is None or ref <= 0 or cost == float("inf") or ref == float("inf"):
        return None
    return (cost - ref) / ref * 100.0


def _sol_row(
    inst_name: str,
    group: str,
    m: int,
    n: int,
    sol: SSCFLPSolution,
    milp_cost: float | None,
    capopt_ms: float | None,
    total_time_sec: float | None = None,
) -> dict[str, object]:
    moves = sol.metadata.get("move_counts", {})
    return {
        "instance": inst_name,
        "group": group,
        "m": m,
        "n": n,
        "method": sol.method,
        "feasible": sol.feasible,
        "status": sol.metadata.get("status", "OK" if sol.feasible else "INFEASIBLE"),
        "num_open": sol.num_open if sol.feasible else None,
        "fixed_cost": round(sol.fixed_cost, 4) if sol.feasible else None,
        "service_cost": round(sol.service_cost, 4) if sol.feasible else None,
        "total_cost": round(sol.total_cost, 4) if sol.feasible else None,
        "milp_gap_pct": round(_gap_pct(sol.total_cost, milp_cost), 4)
        if _gap_pct(sol.total_cost, milp_cost) is not None
        else None,
        "solver_mip_gap_pct": round(sol.metadata["mip_gap"] * 100.0, 4)
        if sol.metadata.get("mip_gap") is not None
        else None,
        "capopt_multisource": capopt_ms,
        "single_vs_multi_pct": round(_gap_pct(sol.total_cost, capopt_ms), 4)
        if (sol.method == "MILP_SCIP" and _gap_pct(sol.total_cost, capopt_ms) is not None)
        else None,
        "runtime_sec": round(sol.runtime_sec, 6),
        "total_runtime_sec": round(total_time_sec if total_time_sec is not None else sol.runtime_sec, 6),
        "init_improvement_pct": round(sol.metadata["improvement_pct"], 4)
        if sol.metadata.get("improvement_pct") is not None
        else None,
        "iterations": sol.metadata.get("iterations"),
        "moves_reassign": moves.get("reassign"),
        "moves_close": moves.get("close"),
        "moves_open": moves.get("open"),
        "moves_swap": moves.get("swap"),
        "moves_exchange": moves.get("exchange"),
    }


def run_benchmark(
    data_dir: str | Path = "data",
    results_dir: str | Path = "results",
    time_limit_sec: float = 120.0,
    instances: list[str] | None = None,
    use_exchange: bool = True,
) -> list[dict[str, object]]:
    data_path = Path(data_dir)
    out_path = Path(results_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    names = instances or standard_instance_names()
    capopt = parse_capopt(data_path / "capopt.txt")
    rows: list[dict[str, object]] = []

    mode_label = "5-move (with exchange)" if use_exchange else "4-move (no exchange)"
    print(f"Benchmarking {len(names)} instances (MILP time limit: {time_limit_sec:.1f}s, VND: {mode_label})...")
    header = (
        f"{'Instance':<8} {'m×n':<6} {'MILP (SCIP)':>12} {'G1':>12} {'G1_v2':>12} "
        f"{'G2':>12} {'LS(G1)':>12} {'LS(G1_v2)':>12} {'LS(G2)':>12} {'Best(LS1,LS2)':>13}"
    )
    print(header)
    print("-" * len(header))

    for name in names:
        fpath = data_path / f"{name}.txt"
        if not fpath.exists():
            raise FileNotFoundError(
                f"Missing instance file {fpath}. Run `python -m src.download_data` first."
            )
        inst = parse_orlib_cap_file(fpath, name=name)
        group = instance_group(name)
        ms_opt = capopt.get(name)

        milp_sol = solve_milp_scip(inst, time_limit_sec=time_limit_sec)
        milp_cost = milp_sol.total_cost if milp_sol.feasible else None

        g1_sol = greedy_1_value_ratio(inst)
        g1_v2_sol = greedy_1_v2_reassign(inst)
        g2_sol = greedy_2_hard_customers(inst)

        ls_g1_sol = local_search(
            inst, g1_sol, include_swap=True, use_exchange=use_exchange, method_name="LS_Greedy_1"
        )
        ls_g1_v2_sol = local_search(
            inst, g1_v2_sol, include_swap=True, use_exchange=use_exchange, method_name="LS_Greedy_1_v2"
        )
        ls_g2_sol = local_search(
            inst, g2_sol, include_swap=True, use_exchange=use_exchange, method_name="LS_Greedy_2"
        )

        rows.append(_sol_row(name, group, inst.m, inst.n, milp_sol, milp_cost, ms_opt))
        rows.append(_sol_row(name, group, inst.m, inst.n, g1_sol, milp_cost, ms_opt))
        rows.append(_sol_row(name, group, inst.m, inst.n, g1_v2_sol, milp_cost, ms_opt))
        rows.append(_sol_row(name, group, inst.m, inst.n, g2_sol, milp_cost, ms_opt))
        rows.append(
            _sol_row(
                name,
                group,
                inst.m,
                inst.n,
                ls_g1_sol,
                milp_cost,
                ms_opt,
                total_time_sec=ls_g1_sol.metadata.get("total_runtime_with_init_sec"),
            )
        )
        rows.append(
            _sol_row(
                name,
                group,
                inst.m,
                inst.n,
                ls_g1_v2_sol,
                milp_cost,
                ms_opt,
                total_time_sec=ls_g1_v2_sol.metadata.get("total_runtime_with_init_sec"),
            )
        )
        rows.append(
            _sol_row(
                name,
                group,
                inst.m,
                inst.n,
                ls_g2_sol,
                milp_cost,
                ms_opt,
                total_time_sec=ls_g2_sol.metadata.get("total_runtime_with_init_sec"),
            )
        )

        # Keep "Best LS Gap" explicitly defined over LS_Greedy_1 and LS_Greedy_2
        best_ls = min(
            (s.total_cost for s in (ls_g1_sol, ls_g2_sol) if s.feasible),
            default=float("inf"),
        )
        best_gap = _gap_pct(best_ls, milp_cost)
        gap_str = f"{best_gap:.2f}%" if best_gap is not None else "N/A"
        print(
            f"{name:<8} {inst.m}x{inst.n:<3} "
            f"{milp_sol.total_cost:12.2f} {g1_sol.total_cost:12.2f} {g1_v2_sol.total_cost:12.2f} "
            f"{g2_sol.total_cost:12.2f} {ls_g1_sol.total_cost:12.2f} {ls_g1_v2_sol.total_cost:12.2f} "
            f"{ls_g2_sol.total_cost:12.2f} {gap_str:>13}"
        )

    csv_file = out_path / "benchmark_results.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_file = out_path / "benchmark_results.json"
    json_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {csv_file} and {json_file}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark MILP, Greedy 1/1_v2/2, and VND Local Search on SSCFLP."
    )
    parser.add_argument("--data-dir", default="data", help="Directory containing cap*.txt files.")
    parser.add_argument("--results-dir", default="results", help="Output directory for CSV/JSON.")
    parser.add_argument("--time-limit", type=float, default=120.0, help="OR-Tools SCIP time limit per instance (s).")
    parser.add_argument("--instances", nargs="*", help="Optional subset of instance names (e.g., cap41 cap51).")
    parser.add_argument(
        "--no-exchange",
        action="store_true",
        help="Disable Move 5 (pairwise customer exchange) for 4-move ablation runs.",
    )
    args = parser.parse_args()
    run_benchmark(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        time_limit_sec=args.time_limit,
        instances=args.instances,
        use_exchange=not args.no_exchange,
    )


if __name__ == "__main__":
    main()
