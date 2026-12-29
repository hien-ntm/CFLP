"""Generate summary tables, exchange ablation CSV, and comparison charts from benchmark results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUP_ORDER = [
    "IV (16×50)",
    "V (16×50)",
    "VI (16×50)",
    "VII (16×50)",
    "VIII (25×50)",
    "IX (25×50)",
    "X (25×50)",
    "XI (50×50)",
    "XII (50×50)",
    "XIII (50×50)",
]

METHOD_ORDER = [
    "MILP_SCIP",
    "Greedy_1",
    "Greedy_1_v2",
    "Greedy_2",
    "LS_Greedy_1",
    "LS_Greedy_1_v2",
    "LS_Greedy_2",
]

GREEDY_METHODS = ["Greedy_1", "Greedy_1_v2", "Greedy_2"]
LS_METHODS = ["LS_Greedy_1", "LS_Greedy_1_v2", "LS_Greedy_2"]
ILS_METHODS = ["ILS_Greedy_1", "ILS_Greedy_1_v2", "ILS_Greedy_2"]


def _instance_sort_key(name: str) -> int:
    try:
        return int(name.replace("cap", ""))
    except ValueError:
        return 999999


def _ordered_groups(groups: list[str]) -> list[str]:
    present = set(groups)
    ordered = [g for g in GROUP_ORDER if g in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def _feasible_subset(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Return rows restricted to instances where MILP_SCIP is feasible."""
    all_instances = df["instance"].nunique()
    feas_instances = set(
        df.loc[(df["method"] == "MILP_SCIP") & (df["feasible"].astype(bool)), "instance"]
    )
    feas_df = df[df["instance"].isin(feas_instances)].copy()
    return feas_df, len(feas_instances), all_instances


def _load_ils_mean_by_instance(out_dir: Path, feas_instances: set[str]) -> pd.DataFrame | None:
    ils_path = out_dir / "ils_runs.csv"
    if not ils_path.exists():
        print(f"Note: {ils_path} not found; ILS curves will be omitted from charts.")
        return None
    ils_df = pd.read_csv(ils_path)
    ils_df = ils_df[ils_df["instance"].isin(feas_instances)].copy()
    if ils_df.empty:
        return None
    ils_df["method"] = "ILS_" + ils_df["start"].astype(str)
    grouped = (
        ils_df.groupby(["instance", "group", "method"], as_index=False)
        .agg(
            milp_gap_pct=("milp_gap_pct", "mean"),
            total_runtime_sec=("runtime_sec", "mean"),
            num_open=("num_open", "mean"),
        )
    )
    return grouped


def _save_summary_tables(
    feas_df: pd.DataFrame, n_feas: int, n_total: int, out_dir: Path
) -> pd.DataFrame:
    present_methods = [m for m in METHOD_ORDER if m in set(feas_df["method"])]
    rows: list[dict[str, object]] = []
    for method in present_methods:
        sub = feas_df[feas_df["method"] == method]
        gaps = sub["milp_gap_pct"].dropna()
        rows.append(
            {
                "method": method,
                "total_instances": n_total,
                "feasible_count": int(sub["feasible"].astype(bool).sum()),
                "milp_feasible_instances": n_feas,
                "optimal_matches": int((gaps.abs() <= 1e-4).sum()),
                "avg_gap_pct": float(gaps.mean()) if not gaps.empty else np.nan,
                "median_gap_pct": float(gaps.median()) if not gaps.empty else np.nan,
                "max_gap_pct": float(gaps.max()) if not gaps.empty else np.nan,
                "avg_runtime_sec": float(sub["runtime_sec"].mean()),
                "avg_total_runtime_sec": float(sub["total_runtime_sec"].mean()),
                "avg_num_open": float(sub["num_open"].mean()),
                "avg_init_improvement_pct": float(sub["init_improvement_pct"].dropna().mean())
                if not sub["init_improvement_pct"].dropna().empty
                else np.nan,
            }
        )
    overall = pd.DataFrame(rows)
    overall.to_csv(out_dir / "summary_overall.csv", index=False)

    groups_sorted = _ordered_groups(feas_df["group"].unique().tolist())
    group_rows: list[dict[str, object]] = []
    for group in groups_sorted:
        for method in present_methods:
            sub = feas_df[(feas_df["group"] == group) & (feas_df["method"] == method)]
            if sub.empty:
                continue
            gaps = sub["milp_gap_pct"].dropna()
            group_rows.append(
                {
                    "group": group,
                    "method": method,
                    "avg_gap_pct": float(gaps.mean()) if not gaps.empty else np.nan,
                    "max_gap_pct": float(gaps.max()) if not gaps.empty else np.nan,
                    "avg_runtime_sec": float(sub["total_runtime_sec"].mean()),
                    "avg_num_open": float(sub["num_open"].mean()),
                }
            )
    by_group = pd.DataFrame(group_rows)
    by_group.to_csv(out_dir / "summary_by_group.csv", index=False)
    return overall


def _save_ablation_exchange(
    feas_5move_df: pd.DataFrame, out_dir: Path
) -> pd.DataFrame | None:
    ablation_csv = out_dir / "ablation_4move" / "benchmark_results.csv"
    if not ablation_csv.exists():
        print(f"Note: {ablation_csv} not found; skipping ablation_exchange.csv.")
        return None
    df_4 = pd.read_csv(ablation_csv)
    feas_4_df, _, _ = _feasible_subset(df_4)

    ls_present = [m for m in LS_METHODS if m in set(feas_5move_df["method"]) and m in set(feas_4_df["method"])]
    rows: list[dict[str, object]] = []
    for method in ls_present:
        s4 = feas_4_df[feas_4_df["method"] == method]
        s5 = feas_5move_df[feas_5move_df["method"] == method]
        g4 = s4["milp_gap_pct"].dropna()
        g5 = s5["milp_gap_pct"].dropna()
        ex_moves = (
            int(s5["moves_exchange"].fillna(0).sum()) if "moves_exchange" in s5.columns else 0
        )
        ex_insts = (
            int((s5["moves_exchange"].fillna(0) > 0).sum()) if "moves_exchange" in s5.columns else 0
        )
        rows.append(
            {
                "method": method,
                "avg_gap_4move_pct": round(float(g4.mean()), 4),
                "max_gap_4move_pct": round(float(g4.max()), 4),
                "optima_4move": int((g4.abs() <= 1e-4).sum()),
                "avg_time_4move_sec": round(float(s4["total_runtime_sec"].mean()), 6),
                "avg_gap_5move_pct": round(float(g5.mean()), 4),
                "max_gap_5move_pct": round(float(g5.max()), 4),
                "optima_5move": int((g5.abs() <= 1e-4).sum()),
                "avg_time_5move_sec": round(float(s5["total_runtime_sec"].mean()), 6),
                "gap_delta_pct": round(float(g5.mean() - g4.mean()), 4),
                "total_exchange_moves": ex_moves,
                "instances_using_exchange": ex_insts,
            }
        )
    ablation = pd.DataFrame(rows)
    ablation.to_csv(out_dir / "ablation_exchange.csv", index=False)
    print(f"Saved 4-move vs. 5-move exchange ablation to {out_dir / 'ablation_exchange.csv'}")
    return ablation


def _plot_optimality_gap(
    feas_df: pd.DataFrame,
    ils_mean: pd.DataFrame | None,
    n_feas: int,
    fig_dir: Path,
) -> None:
    groups_sorted = _ordered_groups(feas_df["group"].unique().tolist())

    top_methods = [m for m in GREEDY_METHODS if m in set(feas_df["method"])]
    bottom_df = feas_df[feas_df["method"].isin(LS_METHODS)].copy()
    if ils_mean is not None:
        bottom_df = pd.concat(
            [bottom_df[["instance", "group", "method", "milp_gap_pct"]], ils_mean[["instance", "group", "method", "milp_gap_pct"]]],
            ignore_index=True,
        )
    bottom_methods = [m for m in (LS_METHODS + ILS_METHODS) if m in set(bottom_df["method"])]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12.5, 8.2), sharex=True)

    # Top panel: Greedy heuristics (linear scale)
    p_top = (
        feas_df[feas_df["method"].isin(top_methods)]
        .pivot_table(index="group", columns="method", values="milp_gap_pct", aggfunc="mean")
        .reindex(index=groups_sorted, columns=top_methods)
    )
    p_top.plot(kind="bar", ax=ax_top, width=0.72)
    ax_top.set_title(f"Average Optimality Gap vs. Exact MILP (SCIP) — {n_feas} Feasible Instances")
    ax_top.set_ylabel("Greedy Mean Gap (%)\n[linear scale]")
    ax_top.grid(axis="y", linestyle="--", alpha=0.4)
    ax_top.legend(title="Constructive Heuristics", loc="upper left", ncol=len(top_methods))
    ax_top.tick_params(axis="x", which="both", bottom=False)

    # Bottom panel: VND Local Search & ILS (linear scale, much smaller range)
    p_bot = (
        bottom_df.pivot_table(index="group", columns="method", values="milp_gap_pct", aggfunc="mean")
        .reindex(index=groups_sorted, columns=bottom_methods)
    )
    p_bot.plot(kind="bar", ax=ax_bot, width=0.80)
    ax_bot.set_xlabel("OR-Library Problem Set (m × n, numeric order)")
    ax_bot.set_ylabel("LS / ILS Mean Gap (%)\n[linear scale — zoomed]")
    ax_bot.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bot.legend(
        title="Local Search & ILS (mean over 5 seeds)",
        loc="upper right",
        ncol=min(3, len(bottom_methods)),
        fontsize=8.5,
    )
    plt.setp(ax_bot.get_xticklabels(), rotation=20, ha="right")

    fig.align_ylabels([ax_top, ax_bot])
    plt.tight_layout()
    plt.savefig(fig_dir / "optimality_gap.png", dpi=180)
    plt.close()


def _plot_runtime(
    feas_df: pd.DataFrame,
    ils_mean: pd.DataFrame | None,
    n_feas: int,
    fig_dir: Path,
) -> None:
    groups_sorted = _ordered_groups(feas_df["group"].unique().tolist())
    combined = feas_df[["instance", "group", "method", "total_runtime_sec"]].copy()
    if ils_mean is not None:
        combined = pd.concat(
            [combined, ils_mean[["instance", "group", "method", "total_runtime_sec"]]],
            ignore_index=True,
        )
    methods = [m for m in (METHOD_ORDER + ILS_METHODS) if m in set(combined["method"])]
    pivot = (
        combined.pivot_table(index="group", columns="method", values="total_runtime_sec", aggfunc="mean")
        .reindex(index=groups_sorted, columns=methods)
    )

    ax = pivot.plot(kind="bar", figsize=(13, 5.8), width=0.84, logy=True)
    ax.set_title(f"Average Total Runtime Across the {n_feas} Feasible Instances (Log Scale)")
    ax.set_xlabel("OR-Library Problem Set (m × n, numeric order)")
    ax.set_ylabel("Mean Runtime (seconds, log scale)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Method", bbox_to_anchor=(1.01, 1.0), loc="upper left", fontsize=8.5)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "runtime_comparison.png", dpi=180)
    plt.close()


def _plot_ls_improvement(feas_df: pd.DataFrame, n_feas: int, fig_dir: Path) -> None:
    ls_present = [m for m in LS_METHODS if m in set(feas_df["method"])]
    ls_df = feas_df[feas_df["method"].isin(ls_present)].copy()
    inst_sorted = sorted(ls_df["instance"].unique().tolist(), key=_instance_sort_key)
    pivot = (
        ls_df.pivot_table(index="instance", columns="method", values="init_improvement_pct")
        .reindex(index=inst_sorted, columns=ls_present)
    )

    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    x = np.arange(len(pivot.index))
    w = 0.8 / max(1, len(ls_present))
    offsets = (np.arange(len(ls_present)) - (len(ls_present) - 1) / 2.0) * w
    for method, offset in zip(ls_present, offsets):
        ax.bar(x + offset, pivot[method], width=w, label=method)

    ax.set_title(
        f"Cost Reduction Achieved by VND Local Search Over Initial Greedy ({n_feas} Feasible Instances)"
    )
    ax.set_xlabel("Instance (numeric order)")
    ax.set_ylabel("Improvement (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=55, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "greedy_vs_ls_improvement.png", dpi=180)
    plt.close()


def _plot_cost_breakdown(feas_df: pd.DataFrame, n_feas: int, fig_dir: Path) -> None:
    methods = [m for m in METHOD_ORDER if m in set(feas_df["method"])]
    agg = feas_df.groupby("method")[["fixed_cost", "service_cost"]].mean().reindex(methods)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(agg.index))
    ax.bar(x, agg["fixed_cost"], label="Fixed Opening Cost")
    ax.bar(x, agg["service_cost"], bottom=agg["fixed_cost"], label="Service / Assignment Cost")
    ax.set_title(f"Average Cost Breakdown Across the {n_feas} Feasible OR-Library Instances")
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index, rotation=18, ha="right")
    ax.set_ylabel("Mean Cost")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "cost_breakdown.png", dpi=180)
    plt.close()


def analyze(results_dir: str | Path = "results") -> None:
    out_dir = Path(results_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "benchmark_results.csv"
    df = pd.read_csv(csv_path)
    feas_df, n_feas, n_total = _feasible_subset(df)
    feas_instances = set(feas_df["instance"].unique())

    overall = _save_summary_tables(feas_df, n_feas, n_total, out_dir)
    _save_ablation_exchange(feas_df, out_dir)
    ils_mean = _load_ils_mean_by_instance(out_dir, feas_instances)

    _plot_optimality_gap(feas_df, ils_mean, n_feas, fig_dir)
    _plot_runtime(feas_df, ils_mean, n_feas, fig_dir)
    _plot_ls_improvement(feas_df, n_feas, fig_dir)
    _plot_cost_breakdown(feas_df, n_feas, fig_dir)

    print(f"=== Overall Summary ({n_feas}/{n_total} MILP-feasible instances used for all averages) ===")
    print(overall.to_string(index=False))
    print(f"\nSaved summary CSVs to {out_dir} and charts to {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SSCFLP benchmark results and generate plots.")
    parser.add_argument("--results-dir", default="results", help="Directory containing benchmark_results.csv.")
    args = parser.parse_args()
    analyze(results_dir=args.results_dir)


if __name__ == "__main__":
    main()
