"""Exact MILP solver for SSCFLP using Google OR-Tools (SCIP backend)."""

from __future__ import annotations

import time
from ortools.linear_solver import pywraplp

from .instance import SSCFLPInstance, SSCFLPSolution, build_solution

STATUS_NAMES = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
}


def solve_milp_scip(
    inst: SSCFLPInstance,
    time_limit_sec: float = 120.0,
    include_linking: bool = True,
) -> SSCFLPSolution:
    """Solve SSCFLP exactly with OR-Tools SCIP backend.

    Model matches Section 2 of the assignment (problem_statement.pdf):
        min  sum_{i in I} f_i y_i + sum_{i in I} sum_{j in J} c_{ij} x_{ij}
        s.t. sum_{i in I} x_{ij} = 1          for all j in J
             sum_{j in J} d_j x_{ij} <= s_i y_i  for all i in I
             x_{ij} <= y_i                    for all i in I, j in J
             x_{ij}, y_i in {0, 1}
    """
    t0 = time.perf_counter()
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("OR-Tools SCIP solver backend is not available.")

    solver.SetTimeLimit(int(time_limit_sec * 1000))

    m, n = inst.m, inst.n
    y = [solver.BoolVar(f"y_{i}") for i in range(m)]
    x = [[solver.BoolVar(f"x_{i}_{j}") for j in range(n)] for i in range(m)]

    # Constraint 1: Each customer is assigned to exactly one facility
    for j in range(n):
        solver.Add(solver.Sum(x[i][j] for i in range(m)) == 1)

    # Constraint 2: Facility capacity limit
    for i in range(m):
        solver.Add(
            solver.Sum(inst.demands[j] * x[i][j] for j in range(n))
            <= inst.capacities[i] * y[i]
        )

    # Constraint 3: Linking constraint (explicitly recommended in problem_statement.pdf p.3)
    if include_linking:
        for i in range(m):
            yi = y[i]
            row = x[i]
            for j in range(n):
                solver.Add(row[j] <= yi)

    # Objective: Minimize fixed opening cost + service cost
    objective = solver.Objective()
    for i in range(m):
        objective.SetCoefficient(y[i], inst.fixed_costs[i])
        row = x[i]
        cost_row = inst.costs[i]
        for j in range(n):
            objective.SetCoefficient(row[j], cost_row[j])
    objective.SetMinimization()

    status = solver.Solve()
    elapsed = time.perf_counter() - t0
    status_str = STATUS_NAMES.get(status, f"UNKNOWN({status})")

    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return SSCFLPSolution(
            instance_name=inst.name,
            method="MILP_SCIP",
            assign=[],
            open_facilities=[False] * m,
            fixed_cost=float("inf"),
            service_cost=float("inf"),
            total_cost=float("inf"),
            runtime_sec=elapsed,
            feasible=False,
            message=f"Solver status: {status_str}",
            metadata={
                "status": status_str,
                "best_bound": None,
                "mip_gap": None,
                "nodes": solver.nodes(),
                "iterations": solver.iterations(),
            },
        )

    open_flags = [y[i].solution_value() > 0.5 for i in range(m)]
    assign = [max(range(m), key=lambda i: x[i][j].solution_value()) for j in range(n)]

    # Auto-close any facility that the solver marked open with zero demand (if f_i > 0 it won't happen)
    used = {i for i in assign}
    eff_open = [i in used for i in range(m)]
    # Keep solver's flags if all open have >= 0 cost effect; for zero fixed cost either is valid
    for i in range(m):
        if open_flags[i] and i not in used and inst.fixed_costs[i] == 0:
            eff_open[i] = True

    best_bound = float(objective.BestBound())
    obj_val = float(objective.Value())
    mip_gap = abs(obj_val - best_bound) / max(1e-9, abs(obj_val))

    return build_solution(
        inst=inst,
        method="MILP_SCIP",
        assign=assign,
        runtime_sec=elapsed,
        open_facilities=eff_open,
        metadata={
            "status": status_str,
            "solver_objective": obj_val,
            "best_bound": best_bound,
            "mip_gap": mip_gap,
            "nodes": solver.nodes(),
            "iterations": solver.iterations(),
            "wall_time_ms": solver.wall_time(),
        },
    )
