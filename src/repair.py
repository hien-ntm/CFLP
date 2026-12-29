"""Repair a partial assignment left behind by a greedy that got stuck."""

from __future__ import annotations

from .instance import SSCFLPInstance, SSCFLPSolution, build_solution


def _place(inst: SSCFLPInstance, assign: list[int], rem: list[float], j: int) -> bool:
    d, c, f = inst.demands, inst.costs, inst.fixed_costs
    used = {i for i in assign if i >= 0}
    opening = lambda i: 0.0 if i in used else f[i]
    m = inst.m

    # 1. direct placement
    fits = [i for i in range(m) if rem[i] + 1e-9 >= d[j]]
    if fits:
        i = min(fits, key=lambda i: c[i][j] + opening(i))
        assign[j] = i
        rem[i] -= d[j]
        return True

    # 2. relocate one customer a (i -> k) to make room for j at i
    best = None
    for a, i in enumerate(assign):
        if i < 0 or rem[i] + d[a] + 1e-9 < d[j]:
            continue
        for k in range(m):
            if k == i or rem[k] + 1e-9 < d[a]:
                continue
            delta = c[i][j] + c[k][a] - c[i][a] + opening(k)
            if best is None or delta < best[0]:
                best = (delta, a, i, k)
    if best:
        _, a, i, k = best
        assign[a], assign[j] = k, i
        rem[i] += d[a] - d[j]
        rem[k] -= d[a]
        return True

    # 3. exchange a (at i) with a smaller b (at k) so that j fits at i
    for a, i in enumerate(assign):
        if i < 0:
            continue
        for b, k in enumerate(assign):
            if k < 0 or k == i or d[b] >= d[a]:
                continue
            gain = d[a] - d[b]
            if rem[i] + gain + 1e-9 < d[j] or rem[k] - gain < -1e-9:
                continue
            cand = (c[i][j] + c[k][a] + c[i][b] - c[i][a] - c[k][b], a, b, i, k)
            if best is None or cand < best:
                best = cand
    if best:
        _, a, b, i, k = best
        assign[a], assign[b], assign[j] = k, i, i
        rem[i] += d[a] - d[b] - d[j]
        rem[k] += d[b] - d[a]
        return True
    return False


def repair(inst: SSCFLPInstance, sol: SSCFLPSolution) -> SSCFLPSolution:
    """Return sol unchanged if feasible, else try to place the unassigned customers."""
    if sol.feasible:
        return sol
    assign = list(sol.assign)
    rem = list(inst.capacities)
    for j, i in enumerate(assign):
        if i >= 0:
            rem[i] -= inst.demands[j]
    for j in sorted((j for j, i in enumerate(assign) if i < 0), key=lambda j: -inst.demands[j]):
        if not _place(inst, assign, rem, j):
            return sol
    used = set(assign)
    return build_solution(inst=inst, method=sol.method, assign=assign,
                          runtime_sec=sol.runtime_sec,
                          open_facilities=[i in used for i in range(inst.m)])
