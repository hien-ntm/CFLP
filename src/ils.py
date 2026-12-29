"""Iterated Local Search: close one facility, open another, then run VND."""

from __future__ import annotations

import random
import time

from .instance import SSCFLPInstance, SSCFLPSolution, build_solution
from .local_search import local_search


def _perturb(inst: SSCFLPInstance, assign: list[int], rng: random.Random) -> list[int] | None:
    open_sites = sorted(set(assign))
    closed = [i for i in range(inst.m) if i not in open_sites]
    drop = rng.choice(open_sites)
    pool = [i for i in open_sites if i != drop]
    if closed:
        pool.append(rng.choice(closed))

    load = [0.0] * inst.m
    for j, i in enumerate(assign):
        load[i] += inst.demands[j]

    new = list(assign)
    moved = [j for j in range(inst.n) if assign[j] == drop]
    for j in sorted(moved, key=lambda j: -inst.demands[j]):
        fits = [k for k in pool if load[k] + inst.demands[j] <= inst.capacities[k] + 1e-9]
        if not fits:
            return None
        k = min(fits, key=lambda k: inst.costs[k][j])
        new[j] = k
        load[k] += inst.demands[j]
    return new


def iterated_local_search(
    inst: SSCFLPInstance,
    initial: SSCFLPSolution,
    iterations: int = 100,
    seed: int = 42,
    use_exchange: bool = True,
    method_name: str | None = None,
) -> SSCFLPSolution:
    name = method_name or f"ILS_{initial.method}"
    t0 = time.perf_counter()
    rng = random.Random(seed)
    best = local_search(inst, initial, method_name=name, use_exchange=use_exchange)
    if not best.feasible:
        return best
    for _ in range(iterations):
        assign = _perturb(inst, best.assign, rng)
        if assign is None:
            continue
        used = set(assign)
        start = build_solution(inst=inst, method="perturbed", assign=assign, runtime_sec=0.0,
                               open_facilities=[i in used for i in range(inst.m)])
        cand = local_search(inst, start, method_name=name, use_exchange=use_exchange)
        if cand.total_cost < best.total_cost - 1e-6:
            best = cand
    best.runtime_sec = time.perf_counter() - t0
    best.metadata = {"seed": seed, "iterations": iterations}
    return best
