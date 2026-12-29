"""Greedy constructive heuristics for the Single-Source Capacitated Facility Location Problem.

Implements both heuristics described in Section 3 of the assignment (problem_statement.pdf):
1. Greedy 1: Iteratively open the "most worthwhile" facility maximizing
   estimated service-cost savings divided by fixed opening cost (benefit / f_i),
   then assign suitable unassigned customers while capacity permits.
2. Greedy 2: Assign "hard" customers first (sorted by descending demand, with
   cost-regret tie-breaking), choosing the open or closed facility with the
   smallest incremental cost.
"""

from __future__ import annotations

import time
from .instance import SSCFLPInstance, SSCFLPSolution, build_solution


def _regret(inst: SSCFLPInstance, j: int) -> float:
    """Difference between second-best and best service cost for customer j."""
    if inst.m < 2:
        return 0.0
    col = sorted(inst.costs[i][j] for i in range(inst.m))
    return col[1] - col[0]


def _pack_candidates(
    inst: SSCFLPInstance,
    facility: int,
    unassigned: list[int],
    baseline: dict[int, float],
    rem_cap: float,
) -> tuple[list[int], float]:
    """Select beneficial unassigned customers that fit into a facility.

    Prioritizes customers by descending savings per unit demand to get strong
    benefit density while respecting capacity.
    """
    candidates: list[tuple[float, float, int]] = []
    for j in unassigned:
        dj = inst.demands[j]
        if dj > rem_cap + 1e-9:
            continue
        saving = baseline[j] - inst.costs[facility][j]
        if saving > 0.0:
            density = saving / dj if dj > 0 else float("inf")
            candidates.append((density, saving, j))

    candidates.sort(key=lambda t: (-t[0], -t[1], t[2]))

    selected: list[int] = []
    used = 0.0
    benefit = 0.0
    for _, saving, j in candidates:
        dj = inst.demands[j]
        if used + dj <= rem_cap + 1e-9:
            selected.append(j)
            used += dj
            benefit += saving
    return selected, benefit


def _best_open_facility_for_customer(
    inst: SSCFLPInstance,
    j: int,
    open_flags: list[bool],
    rem_caps: list[float],
) -> int | None:
    """Return the open facility with enough remaining capacity and lowest c[i][j]."""
    dj = inst.demands[j]
    best_i: int | None = None
    best_cost = float("inf")
    for i in range(inst.m):
        if open_flags[i] and rem_caps[i] + 1e-9 >= dj:
            c = inst.costs[i][j]
            if c < best_cost:
                best_cost = c
                best_i = i
    return best_i


def greedy_1_value_ratio(inst: SSCFLPInstance) -> SSCFLPSolution:
    """Greedy 1: Iteratively open the facility with best benefit / opening cost ratio.

    Benefit estimation:
        For each unassigned customer j, baseline[j] is set to the maximum cost
        across all candidate facilities (worst-case service cost). For each closed
        facility i, we pack unassigned customers with positive savings
        (baseline[j] - c[i][j]) ordered by savings/demand while within capacity s_i.
        The facility maximizing benefit[i] / f_i (with f_i == 0 prioritized) is
        opened and those packed customers are assigned to it.

    Fallback for feasibility:
        If no closed facility achieves positive benefit on the remaining customers
        (e.g., all remaining customers have worst cost at remaining sites), we
        assign directly to the cheapest feasible open facility if available, or
        open the closed facility minimizing incremental (f_i + service_cost) that
        fits the largest remaining customer.
    """
    t0 = time.perf_counter()
    m, n = inst.m, inst.n
    open_flags = [False] * m
    rem_caps = list(inst.capacities)
    assign = [-1] * n
    unassigned = set(range(n))
    open_order: list[int] = []

    # Worst-case service cost baseline per customer
    baseline = {j: max(inst.costs[i][j] for i in range(m)) for j in range(n)}

    while unassigned:
        unassigned_list = sorted(unassigned)

        # Evaluate every closed facility
        best_choice: tuple[float, float, float, int, list[int]] | None = None
        for i in range(m):
            if open_flags[i]:
                continue
            selected, benefit = _pack_candidates(inst, i, unassigned_list, baseline, rem_caps[i])
            if not selected or benefit <= 0.0:
                continue
            fi = inst.fixed_costs[i]
            ratio = benefit / fi if fi > 0 else float("inf")
            key = (ratio, benefit, rem_caps[i], -i)
            if best_choice is None or key > best_choice[:4]:
                best_choice = (*key, i, selected)  # type: ignore[assignment]

        # Check if remaining unassigned customers can all be served cheaply by already-open sites
        if best_choice is None:
            # Assign remaining customers one by one by decreasing demand
            for j in sorted(unassigned_list, key=lambda idx: (-inst.demands[idx], -_regret(inst, idx), idx)):
                i_open = _best_open_facility_for_customer(inst, j, open_flags, rem_caps)
                if i_open is not None:
                    assign[j] = i_open
                    rem_caps[i_open] -= inst.demands[j]
                    unassigned.remove(j)
                else:
                    # Must open a new facility capable of serving j
                    best_closed: int | None = None
                    best_inc = float("inf")
                    for i in range(m):
                        if not open_flags[i] and rem_caps[i] + 1e-9 >= inst.demands[j]:
                            inc = inst.fixed_costs[i] + inst.costs[i][j]
                            if inc < best_inc:
                                best_inc = inc
                                best_closed = i
                    if best_closed is None:
                        elapsed = time.perf_counter() - t0
                        return SSCFLPSolution(
                            instance_name=inst.name,
                            method="Greedy_1",
                            assign=assign,
                            open_facilities=open_flags,
                            fixed_cost=float("inf"),
                            service_cost=float("inf"),
                            total_cost=float("inf"),
                            runtime_sec=elapsed,
                            feasible=False,
                            message=f"Greedy 1 stuck: no facility can accommodate customer {j} (d={inst.demands[j]}).",
                        )
                    open_flags[best_closed] = True
                    open_order.append(best_closed)
                    assign[j] = best_closed
                    rem_caps[best_closed] -= inst.demands[j]
                    unassigned.remove(j)
            break

        _, _, _, _, chosen_i, chosen_customers = best_choice
        open_flags[chosen_i] = True
        open_order.append(chosen_i)
        for j in chosen_customers:
            assign[j] = chosen_i
            rem_caps[chosen_i] -= inst.demands[j]
            unassigned.remove(j)

    # Close any open facility left empty (defensive)
    used = set(assign)
    for i in range(m):
        if open_flags[i] and i not in used:
            open_flags[i] = False

    elapsed = time.perf_counter() - t0
    return build_solution(
        inst=inst,
        method="Greedy_1",
        assign=assign,
        runtime_sec=elapsed,
        open_facilities=open_flags,
        metadata={"open_order": open_order},
    )


def greedy_2_hard_customers(inst: SSCFLPInstance) -> SSCFLPSolution:
    """Greedy 2: Assign hardest customers first (decreasing demand).

    Follows Section 3.2 of the assignment (problem_statement.pdf):
    1. Sort customers by demand descending (tie-break by cost regret descending).
    2. For each customer j, evaluate all facilities i with remaining capacity >= d_j:
       - If i is open: incremental cost = c[i][j]
       - If i is closed: incremental cost = f_i + c[i][j]
       Pick facility i* with minimum incremental cost.
    3. Update facility open flag and remaining capacity.
    """
    t0 = time.perf_counter()
    m, n = inst.m, inst.n
    open_flags = [False] * m
    rem_caps = list(inst.capacities)
    assign = [-1] * n
    open_order: list[int] = []

    order = sorted(range(n), key=lambda j: (-inst.demands[j], -_regret(inst, j), j))

    for j in order:
        dj = inst.demands[j]
        best_i: int | None = None
        best_inc = float("inf")
        best_is_open = False

        for i in range(m):
            if rem_caps[i] + 1e-9 < dj:
                continue
            if open_flags[i]:
                inc = inst.costs[i][j]
            else:
                inc = inst.fixed_costs[i] + inst.costs[i][j]
            if inc < best_inc - 1e-12 or (abs(inc - best_inc) <= 1e-12 and open_flags[i] and not best_is_open):
                best_inc = inc
                best_i = i
                best_is_open = open_flags[i]

        if best_i is None:
            elapsed = time.perf_counter() - t0
            return SSCFLPSolution(
                instance_name=inst.name,
                method="Greedy_2",
                assign=assign,
                open_facilities=open_flags,
                fixed_cost=float("inf"),
                service_cost=float("inf"),
                total_cost=float("inf"),
                runtime_sec=elapsed,
                feasible=False,
                message=f"Greedy 2 stuck: no facility has remaining capacity for customer {j} (d={dj}).",
            )

        if not open_flags[best_i]:
            open_flags[best_i] = True
            open_order.append(best_i)
        assign[j] = best_i
        rem_caps[best_i] -= dj

    elapsed = time.perf_counter() - t0
    return build_solution(
        inst=inst,
        method="Greedy_2",
        assign=assign,
        runtime_sec=elapsed,
        open_facilities=open_flags,
        metadata={"open_order": open_order},
    )


def greedy_1_v2_reassign(inst: SSCFLPInstance) -> SSCFLPSolution:
    """Greedy 1 variant: savings are measured against each customer's CURRENT cost.

    Unassigned customers use the worst-case cost as baseline. Assigned customers
    may migrate to a newly opened facility. Ranking stays benefit / f_i.
    """
    t0 = time.perf_counter()
    m, n = inst.m, inst.n
    assign = [-1] * n
    open_flags = [False] * m
    rem = list(inst.capacities)
    worst = [max(inst.costs[i][j] for i in range(m)) for j in range(n)]

    while True:
        pending = -1 in assign
        best = None  # (key, facility, customers)
        for i in range(m):
            if open_flags[i]:
                continue
            cands = []
            for j in range(n):
                base = worst[j] if assign[j] < 0 else inst.costs[assign[j]][j]
                s = base - inst.costs[i][j]
                if s > 0 or assign[j] < 0:
                    cands.append((s, j))
            cands.sort(key=lambda t: -t[0] / max(inst.demands[t[1]], 1e-9))
            free, chosen, gain = rem[i], [], 0.0
            for s, j in cands:
                if inst.demands[j] <= free + 1e-9:
                    chosen.append(j)
                    free -= inst.demands[j]
                    gain += s
            if not chosen:
                continue
            fi = inst.fixed_costs[i]
            worthwhile = gain - fi > 1e-9
            if not pending and not worthwhile:
                continue
            key = (worthwhile, gain / fi if fi > 0 else float("inf"), gain)
            if best is None or key > best[0]:
                best = (key, i, chosen)
        if best is None:
            break
        _, i, chosen = best
        open_flags[i] = True
        for j in chosen:
            if assign[j] >= 0:
                rem[assign[j]] += inst.demands[j]
            assign[j] = i
            rem[i] -= inst.demands[j]

    # Fallback: leftovers go to the cheapest open facility that still has room
    for j in sorted((j for j in range(n) if assign[j] < 0), key=lambda j: -inst.demands[j]):
        i = _best_open_facility_for_customer(inst, j, open_flags, rem)
        if i is not None:
            assign[j] = i
            rem[i] -= inst.demands[j]

    elapsed = time.perf_counter() - t0
    if -1 in assign:
        return SSCFLPSolution(
            instance_name=inst.name, method="Greedy_1_v2", assign=assign,
            open_facilities=open_flags, fixed_cost=float("inf"),
            service_cost=float("inf"), total_cost=float("inf"),
            runtime_sec=elapsed, feasible=False, message="Greedy 1 v2 stuck.")
    used = set(assign)
    return build_solution(inst=inst, method="Greedy_1_v2", assign=assign,
                          runtime_sec=elapsed,
                          open_facilities=[i in used for i in range(m)])
