"""Generate summary tables and comparison charts from benchmark_results.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_summary_tables(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    overall = (
        df.groupby("method", sort=False)
        .agg(
            instances=("instance", "count"),
            feasible_count=("feasible", "sum"),
            optimal_matches=("milp_gap_pct", lambda s: int((s.dropna().abs() <= 1e-4).sum())),
            avg_gap_pct=("milp_gap_pct", "mean"),
            median_gap_pct=("milp_gap_pct", "median"),
            max_gap_pct=("milp_gap_pct", "max"),
            avg_runtime_sec=("runtime_sec", "mean"),
            avg_total_runtime_sec=("total_runtime_sec", "mean"),
            avg_num_open=("num_open", "mean"),
            avg_init_improvement_pct=("init_improvement_pct", "mean"),
        )
        .reset_index()
    )
    overall.to_csv(out_dir / "summary_overall.csv", index=False)

    by_group = (
        df.groupby(["group", "method"], sort=False)
        .agg(
            avg_gap_pct=("milp_gap_pct", "mean"),
            max_gap_pct=("milp_gap_pct", "max"),
            avg_runtime_sec=("total_runtime_sec", "mean"),
            avg_num_open=("num_open", "mean"),
        )
        .reset_index()
    )
    by_group.to_csv(out_dir / "summary_by_group.csv", index=False)
    return overall


def _plot_optimality_gap(df: pd.DataFrame, fig_dir: Path) -> None:
    heuristics = ["Greedy_1", "Greedy_2", "LS_Greedy_1", "LS_Greedy_2"]
    sub = df[df["method"].isin(heuristics)].copy()
    pivot = sub.pivot_table(index="group", columns="method", values="milp_gap_pct", aggfunc="mean")
    pivot = pivot[[c for c in heuristics if c in pivot.columns]]

    ax = pivot.plot(kind="bar", figsize=(12, 5.5), width=0.8)
    ax.set_title("Average Optimality Gap vs. Exact MILP (SCIP) by Problem Set")
    ax.set_xlabel("OR-Library Problem Set (m × n)")
    ax.set_ylabel("Mean Gap (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Method")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "optimality_gap.png", dpi=180)
    plt.close()


def _plot_runtime(df: pd.DataFrame, fig_dir: Path) -> None:
    methods = ["MILP_SCIP", "Greedy_1", "Greedy_2", "LS_Greedy_1", "LS_Greedy_2"]
    pivot = df.pivot_table(index="group", columns="method", values="total_runtime_sec", aggfunc="mean")
    pivot = pivot[[c for c in methods if c in pivot.columns]]

    ax = pivot.plot(kind="bar", figsize=(12, 5.5), width=0.82, logy=True)
    ax.set_title("Average Total Runtime by Problem Set (Log Scale)")
    ax.set_xlabel("OR-Library Problem Set (m × n)")
    ax.set_ylabel("Mean Runtime (seconds, log scale)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Method")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "runtime_comparison.png", dpi=180)
    plt.close()


def _plot_ls_improvement(df: pd.DataFrame, fig_dir: Path) -> None:
    ls_df = df[df["method"].isin(["LS_Greedy_1", "LS_Greedy_2"])].copy()
    pivot = ls_df.pivot_table(index="instance", columns="method", values="init_improvement_pct")

    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(pivot.index))
    w = 0.4
    if "LS_Greedy_1" in pivot.columns:
        ax.bar(x - w / 2, pivot["LS_Greedy_1"], width=w, label="LS on Greedy 1")
    if "LS_Greedy_2" in pivot.columns:
        ax.bar(x + w / 2, pivot["LS_Greedy_2"], width=w, label="LS on Greedy 2")
    ax.set_title("Cost Reduction Achieved by Local Search Over Initial Greedy Solution")
    ax.set_xlabel("Instance")
    ax.set_ylabel("Improvement (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "greedy_vs_ls_improvement.png", dpi=180)
    plt.close()


def _plot_cost_breakdown(df: pd.DataFrame, fig_dir: Path) -> None:
    methods = ["MILP_SCIP", "Greedy_1", "Greedy_2", "LS_Greedy_1", "LS_Greedy_2"]
    agg = df.groupby("method")[["fixed_cost", "service_cost"]].mean().reindex(methods)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(agg.index))
    ax.bar(x, agg["fixed_cost"], label="Fixed Opening Cost")
    ax.bar(x, agg["service_cost"], bottom=agg["fixed_cost"], label="Service / Assignment Cost")
    ax.set_title("Average Cost Breakdown Across All 37 OR-Library Instances")
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index, rotation=15)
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
    overall = _save_summary_tables(df, out_dir)

    _plot_optimality_gap(df, fig_dir)
    _plot_runtime(df, fig_dir)
    _plot_ls_improvement(df, fig_dir)
    _plot_cost_breakdown(df, fig_dir)

    print("=== Overall Summary ===")
    print(overall.to_string(index=False))
    print(f"\nSaved summary CSVs to {out_dir} and charts to {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SSCFLP benchmark results and generate plots.")
    parser.add_argument("--results-dir", default="results", help="Directory containing benchmark_results.csv.")
    args = parser.parse_args()
    analyze(results_dir=args.results_dir)


if __name__ == "__main__":
    main()
