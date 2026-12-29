"""Tight-capacity stress test on random instances."""

from __future__ import annotations

import random

from .greedy import greedy_1_value_ratio, greedy_1_v2_reassign, greedy_2_hard_customers
from .instance import SSCFLPInstance
from .repair import repair


def make_tight_instance(m: int, n: int, seed: int, slack: float) -> SSCFLPInstance:
    """Total capacity is slack * total demand (up to rounding down to 0.1)."""
    rng = random.Random(seed)
    demands = [float(rng.randint(5, 25)) for _ in range(n)]
    weights = [rng.uniform(0.8, 1.3) for _ in range(m)]
    scale = slack * sum(demands) / sum(weights)
    capacities = [int(w * scale * 10) / 10 for w in weights]
    fixed = [float(rng.randint(150, 500)) for _ in range(m)]
    costs = [[float(rng.randint(10, 120)) for _ in range(n)] for _ in range(m)]
    return SSCFLPInstance(name=f"tight_{m}x{n}_{slack}_{seed}", m=m, n=n,
                          capacities=capacities, fixed_costs=fixed,
                          demands=demands, costs=costs)


def run(slack: float, target: int = 100, m: int = 8, n: int = 25) -> dict:
    from .milp_solver import solve_milp_scip  # needs ortools

    greedies = {"G1": greedy_1_value_ratio, "G1_v2": greedy_1_v2_reassign,
                "G2": greedy_2_hard_customers}
    out = {"slack": slack, "milp_feasible": 0, "skipped": 0, "seeds_used": 0}
    out.update({f"{k}_fail": 0 for k in greedies})
    out.update({f"{k}_fail_after_repair": 0 for k in greedies})
    seed = 0
    while out["milp_feasible"] < target and seed < 10 * target:
        inst = make_tight_instance(m, n, seed, slack)
        seed += 1
        if not solve_milp_scip(inst, time_limit_sec=10).feasible:
            out["skipped"] += 1
            continue
        out["milp_feasible"] += 1
        for k, fn in greedies.items():
            sol = fn(inst)
            out[f"{k}_fail"] += not sol.feasible
            out[f"{k}_fail_after_repair"] += not repair(inst, sol).feasible
    out["seeds_used"] = seed
    return out


if __name__ == "__main__":
    for s in (1.05, 1.10, 1.20):
        print(run(s), flush=True)
