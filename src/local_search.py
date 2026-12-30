"""Local Search (VND) with fast incremental delta evaluation for SSCFLP.

Implements all four neighborhood moves described in Section 4 of problem_statement.pdf and an extra move (Move 5):
- Move 1 (Reassignment): Move one customer from its open facility to another open facility.
  Automatically accounts for closing the source facility if it becomes empty.
- Move 2 (Close facility): Close one open facility and reassign all its customers to
  remaining open facilities.
- Move 3 (Open + reassign): Open one closed facility and migrate beneficial customers
  to it, accounting for any source facilities that become empty.
- Move 4 (Swap): Close one open facility i, open one closed facility k, reassign i's
  customers to remaining open facilities including k, and pull additional beneficial
  customers into k while capacity permits.
- Move 5 (Exchange, extension beyond the statement): Swap the facilities of two
  customers when both capacities still hold.

Uses steepest-descent (best improvement) per neighborhood phase with fast delta
evaluation matching the formulas on page 5 of problem_statement.pdf.
"""

from __future__ import annotations

import time
from .instance import SSCFLPInstance, SSCFLPSolution, build_solution

EPS = 1e-7


class _LSState:
    """Mutable working state supporting O(1) incremental objective updates."""

    def __init__(self, inst: SSCFLPInstance, assign: list[int], open_flags: list[bool]):
        self.inst = inst
        self.m = inst.m
        self.n = inst.n
        self.assign = list(assign)
        self.open = list(open_flags)
        self.rem = list(inst.capacities)
        self.count = [0] * inst.m

        self.fixed_cost = 0.0
        self.service_cost = 0.0
        for i in range(self.m):
            if self.open[i]:
                self.fixed_cost += inst.fixed_costs[i]

        for j, i in enumerate(self.assign):
            self.rem[i] -= inst.demands[j]
            self.count[i] += 1
            self.service_cost += inst.costs[i][j]

        self.total_cost = self.fixed_cost + self.service_cost

    def apply_changes(
        self,
        reassignments: list[tuple[int, int]],
        delta_expected: float,
    ) -> None:
        """Apply customer reassignments and automatically close emptied facilities."""
        inst = self.inst
        for j, new_i in reassignments:
            old_i = self.assign[j]
            if old_i == new_i:
                continue
            if not self.open[new_i]:
                self.open[new_i] = True
                self.fixed_cost += inst.fixed_costs[new_i]

            dj = inst.demands[j]
            self.assign[j] = new_i
            self.rem[old_i] += dj
            self.rem[new_i] -= dj
            self.count[old_i] -= 1
            self.count[new_i] += 1
            self.service_cost += inst.costs[new_i][j] - inst.costs[old_i][j]

            if self.count[old_i] == 0 and self.open[old_i]:
                self.open[old_i] = False
                self.fixed_cost -= inst.fixed_costs[old_i]

        old_total = self.total_cost
        self.total_cost = self.fixed_cost + self.service_cost
        actual_delta = self.total_cost - old_total
        if abs(actual_delta - delta_expected) > 1e-4 * max(1.0, abs(old_total)):
            raise AssertionError(
                f"Delta mismatch: expected {delta_expected:.6f}, actual {actual_delta:.6f}"
            )


def _best_move_1_reassign(state: _LSState) -> tuple[float, list[tuple[int, int]]] | None:
    """Move 1: Single-customer reassignment between open facilities."""
    inst = state.inst
    open_sites = [i for i in range(state.m) if state.open[i]]
    if len(open_sites) < 2:
        return None

    best_delta = -EPS
    best_move: list[tuple[int, int]] | None = None

    for j in range(state.n):
        i = state.assign[j]
        dj = inst.demands[j]
        cij = inst.costs[i][j]
        close_bonus = inst.fixed_costs[i] if state.count[i] == 1 else 0.0

        for k in open_sites:
            if k == i or state.rem[k] + 1e-9 < dj:
                continue
            delta = inst.costs[k][j] - cij - close_bonus
            if delta < best_delta:
                best_delta = delta
                best_move = [(j, k)]

    if best_move is None:
        return None
    return best_delta, best_move


def _assign_group_to_pool(
    inst: SSCFLPInstance,
    customers: list[int],
    pool: list[int],
    rem_tmp: list[float],
    order_mode: str = "demand",
) -> tuple[bool, list[tuple[int, int]], float]:
    """Greedily assign a list of customers to facilities in `pool`.

    Returns (feasible, reassignments, delta_service_cost).
    """
    if order_mode == "demand":
        ordered = sorted(customers, key=lambda j: (-inst.demands[j], j))
    else:
        # Regret across available facilities in pool
        def reg(j: int) -> float:
            vals = sorted(inst.costs[k][j] for k in pool if inst.capacities[k] + 1e-9 >= inst.demands[j])
            return (vals[1] - vals[0]) if len(vals) >= 2 else 0.0

        ordered = sorted(customers, key=lambda j: (-reg(j), -inst.demands[j], j))

    reassignments: list[tuple[int, int]] = []
    delta_service = 0.0
    for j in ordered:
        dj = inst.demands[j]
        best_k = -1
        best_c = float("inf")
        for k in pool:
            if rem_tmp[k] + 1e-9 >= dj:
                ckj = inst.costs[k][j]
                if ckj < best_c:
                    best_c = ckj
                    best_k = k
        if best_k == -1:
            return False, [], float("inf")
        rem_tmp[best_k] -= dj
        reassignments.append((j, best_k))
        delta_service += best_c
    return True, reassignments, delta_service


def _best_move_2_close(state: _LSState) -> tuple[float, list[tuple[int, int]]] | None:
    """Move 2: Close an open facility and reassign all its customers."""
    inst = state.inst
    open_sites = [i for i in range(state.m) if state.open[i]]
    if len(open_sites) <= 1:
        return None

    best_delta = -EPS
    best_move: list[tuple[int, int]] | None = None

    for i in open_sites:
        customers_i = [j for j in range(state.n) if state.assign[j] == i]
        pool = [k for k in open_sites if k != i]
        total_demand_i = sum(inst.demands[j] for j in customers_i)
        if sum(state.rem[k] for k in pool) + 1e-9 < total_demand_i:
            continue

        old_service_i = sum(inst.costs[i][j] for j in customers_i)
        for mode in ("demand", "regret"):
            rem_tmp = list(state.rem)
            ok, moves, new_service_i = _assign_group_to_pool(inst, customers_i, pool, rem_tmp, order_mode=mode)
            if not ok:
                continue
            delta = -inst.fixed_costs[i] + (new_service_i - old_service_i)
            if delta < best_delta:
                best_delta = delta
                best_move = moves

    if best_move is None:
        return None
    return best_delta, best_move


def _pack_migrations_into_closed(
    state: _LSState,
    k: int,
    already_moved: set[int] | None = None,
    rem_k_init: float | None = None,
    count_override: list[int] | None = None,
) -> tuple[list[tuple[int, int]], float]:
    """Select beneficial customers to migrate to facility k, tracking emptied sites.

    Returns (reassignments, delta_cost_excluding_f_k).
    """
    inst = state.inst
    moved_set = already_moved or set()
    rem_k = inst.capacities[k] if rem_k_init is None else rem_k_init
    counts = list(state.count) if count_override is None else list(count_override)

    # Try two ordering criteria: savings per unit demand, and raw savings
    best_moves: list[tuple[int, int]] = []
    best_delta = 0.0

    for use_density in (True, False):
        candidates: list[tuple[float, float, int]] = []
        for j in range(state.n):
            if j in moved_set:
                continue
            dj = inst.demands[j]
            if dj > rem_k + 1e-9:
                continue
            old_i = state.assign[j]
            saving = inst.costs[old_i][j] - inst.costs[k][j]
            if saving > 0.0:
                score = (saving / dj if dj > 0 else float("inf")) if use_density else saving
                candidates.append((score, saving, j))

        if not candidates:
            continue
        candidates.sort(key=lambda t: (-t[0], -t[1], t[2]))

        cur_rem = rem_k
        cur_counts = list(counts)
        moves: list[tuple[int, int]] = []
        delta = 0.0
        for _, saving, j in candidates:
            dj = inst.demands[j]
            if dj <= cur_rem + 1e-9:
                old_i = state.assign[j]
                moves.append((j, k))
                cur_rem -= dj
                delta -= saving
                cur_counts[old_i] -= 1
                if cur_counts[old_i] == 0:
                    delta -= inst.fixed_costs[old_i]

        if delta < best_delta - 1e-12:
            best_delta = delta
            best_moves = moves

    return best_moves, best_delta


def _best_move_3_open(state: _LSState) -> tuple[float, list[tuple[int, int]]] | None:
    """Move 3: Open a closed facility and migrate beneficial customers to it."""
    inst = state.inst
    closed_sites = [k for k in range(state.m) if not state.open[k]]
    if not closed_sites:
        return None

    best_delta = -EPS
    best_move: list[tuple[int, int]] | None = None

    for k in closed_sites:
        moves, delta_excl_fk = _pack_migrations_into_closed(state, k)
        if not moves:
            continue
        delta = inst.fixed_costs[k] + delta_excl_fk
        if delta < best_delta:
            best_delta = delta
            best_move = moves

    if best_move is None:
        return None
    return best_delta, best_move


def _best_move_4_swap(state: _LSState) -> tuple[float, list[tuple[int, int]]] | None:
    """Move 4: Close one open facility i, open one closed facility k, reassign customers."""
    inst = state.inst
    open_sites = [i for i in range(state.m) if state.open[i]]
    closed_sites = [k for k in range(state.m) if not state.open[k]]
    if not open_sites or not closed_sites:
        return None

    best_delta = -EPS
    best_move: list[tuple[int, int]] | None = None

    # Precompute customers and service cost per open facility
    cust_by_fac = {i: [j for j in range(state.n) if state.assign[j] == i] for i in open_sites}
    demand_by_fac = {i: sum(inst.demands[j] for j in cust_by_fac[i]) for i in open_sites}
    service_by_fac = {i: sum(inst.costs[i][j] for j in cust_by_fac[i]) for i in open_sites}
    total_open_rem = sum(state.rem[t] for t in open_sites)

    for i in open_sites:
        customers_i = cust_by_fac[i]
        other_open = [t for t in open_sites if t != i]
        other_rem = total_open_rem - state.rem[i]
        fi = inst.fixed_costs[i]
        old_service_i = service_by_fac[i]

        for k in closed_sites:
            # Quick necessary capacity check
            if other_rem + inst.capacities[k] + 1e-9 < demand_by_fac[i]:
                continue

            pool = other_open + [k]
            rem_tmp = list(state.rem)
            rem_tmp[k] = inst.capacities[k]
            rem_tmp[i] = 0.0

            ok, base_moves, new_service_i = _assign_group_to_pool(
                inst, customers_i, pool, rem_tmp, order_mode="demand"
            )
            if not ok:
                rem_tmp = list(state.rem)
                rem_tmp[k] = inst.capacities[k]
                rem_tmp[i] = 0.0
                ok, base_moves, new_service_i = _assign_group_to_pool(
                    inst, customers_i, pool, rem_tmp, order_mode="regret"
                )
                if not ok:
                    continue

            delta = inst.fixed_costs[k] - fi + (new_service_i - old_service_i)

            # Check if k still has room to pull beneficial customers from other open facilities
            counts_after = list(state.count)
            counts_after[i] = 0
            for _, target in base_moves:
                counts_after[target] += 1

            extra_moves, extra_delta = _pack_migrations_into_closed(
                state,
                k,
                already_moved=set(customers_i),
                rem_k_init=rem_tmp[k],
                count_override=counts_after,
            )
            if extra_moves:
                delta += extra_delta
                all_moves = base_moves + extra_moves
            else:
                all_moves = base_moves

            # Ensure at least one customer actually lands in k (otherwise this reduces to Move 2)
            if not any(target == k for _, target in all_moves):
                delta -= inst.fixed_costs[k]

            if delta < best_delta:
                best_delta = delta
                best_move = all_moves

    if best_move is None:
        return None
    return best_delta, best_move


def _best_move_5_exchange(state: _LSState) -> tuple[float, list[tuple[int, int]]] | None:
    """Move 5: swap the facilities of two customers."""
    inst = state.inst
    best_delta = -EPS
    best_move = None
    for a in range(state.n):
        i, da = state.assign[a], inst.demands[a]
        for b in range(a + 1, state.n):
            k, db = state.assign[b], inst.demands[b]
            if i == k:
                continue
            if state.rem[i] + da - db < -1e-9 or state.rem[k] + db - da < -1e-9:
                continue
            delta = inst.costs[k][a] + inst.costs[i][b] - inst.costs[i][a] - inst.costs[k][b]
            if delta < best_delta:
                best_delta = delta
                best_move = [(a, k), (b, i)]
    return None if best_move is None else (best_delta, best_move)


def local_search(
    inst: SSCFLPInstance,
    initial_solution: SSCFLPSolution,
    include_swap: bool = True,
    method_name: str | None = None,
    max_iterations: int = 500,
    use_exchange: bool = False,
) -> SSCFLPSolution:
    """Run Variable Neighborhood Descent (VND) starting from an initial feasible solution."""
    if not initial_solution.feasible:
        return SSCFLPSolution(
            instance_name=inst.name,
            method=method_name or f"LS({initial_solution.method})",
            assign=initial_solution.assign,
            open_facilities=initial_solution.open_facilities,
            fixed_cost=float("inf"),
            service_cost=float("inf"),
            total_cost=float("inf"),
            runtime_sec=0.0,
            feasible=False,
            message=f"Cannot start local search from infeasible solution: {initial_solution.message}",
        )

    t0 = time.perf_counter()
    state = _LSState(inst, initial_solution.assign, initial_solution.open_facilities)
    init_cost = state.total_cost

    move_counts = {"reassign": 0, "close": 0, "open": 0, "swap": 0, "exchange": 0}
    iterations = 0
    improved = True

    while improved and iterations < max_iterations:
        improved = False
        iterations += 1

        # Step 1: Reassign one customer
        res = _best_move_1_reassign(state)
        if res is not None:
            delta, moves = res
            state.apply_changes(moves, delta)
            move_counts["reassign"] += 1
            improved = True
            continue

        # Step 2: Close one facility
        res = _best_move_2_close(state)
        if res is not None:
            delta, moves = res
            state.apply_changes(moves, delta)
            move_counts["close"] += 1
            improved = True
            continue

        # Step 3: Open one closed facility + reassign
        res = _best_move_3_open(state)
        if res is not None:
            delta, moves = res
            state.apply_changes(moves, delta)
            move_counts["open"] += 1
            improved = True
            continue

        # Step 4: Swap (close one open, open one closed + reassign)
        if include_swap:
            res = _best_move_4_swap(state)
            if res is not None:
                delta, moves = res
                state.apply_changes(moves, delta)
                move_counts["swap"] += 1
                improved = True
                continue

        # Step 5: Exchange two customers
        if use_exchange:
            res = _best_move_5_exchange(state)
            if res is not None:
                delta, moves = res
                state.apply_changes(moves, delta)
                move_counts["exchange"] += 1
                improved = True
                continue

    elapsed = time.perf_counter() - t0
    name = method_name or f"LS_{initial_solution.method}"
    return build_solution(
        inst=inst,
        method=name,
        assign=state.assign,
        runtime_sec=elapsed,
        open_facilities=state.open,
        metadata={
            "initial_method": initial_solution.method,
            "initial_cost": init_cost,
            "improvement_abs": init_cost - state.total_cost,
            "improvement_pct": ((init_cost - state.total_cost) / init_cost * 100.0) if init_cost > 0 else 0.0,
            "iterations": iterations,
            "move_counts": move_counts,
            "total_runtime_with_init_sec": initial_solution.runtime_sec + elapsed,
        },
    )
