"""Unit tests for SSCFLP parser, validator, greedy heuristics, and local search."""

from __future__ import annotations

import itertools
import random
import tempfile
import unittest
from pathlib import Path

from src.greedy import greedy_1_value_ratio, greedy_2_hard_customers
from src.instance import (
    SSCFLPInstance,
    evaluate_solution,
    parse_orlib_cap_file,
    standard_instance_names,
)
from src.local_search import local_search


def _make_random_instance(m: int, n: int, seed: int = 42, cap_slack: float = 1.8) -> SSCFLPInstance:
    rng = random.Random(seed)
    demands = [float(rng.randint(5, 25)) for _ in range(n)]
    total_d = sum(demands)
    avg_cap = (total_d * cap_slack) / m
    capacities = [round(avg_cap * rng.uniform(0.8, 1.3), 1) for _ in range(m)]
    fixed_costs = [float(rng.randint(150, 500)) for _ in range(m)]
    costs = [[float(rng.randint(10, 120)) for _ in range(n)] for _ in range(m)]
    return SSCFLPInstance(
        name=f"rand_{m}x{n}_{seed}",
        m=m,
        n=n,
        capacities=capacities,
        fixed_costs=fixed_costs,
        demands=demands,
        costs=costs,
    )


def _exact_bruteforce_tiny(inst: SSCFLPInstance) -> float:
    """Exhaustive optimum check for tiny instances (small m and n)."""
    best = float("inf")
    for assign in itertools.product(range(inst.m), repeat=inst.n):
        ok, _, _, _, total, _ = evaluate_solution(inst, list(assign))
        if ok and total < best:
            best = total
    return best


class TestSSCFLP(unittest.TestCase):
    def test_standard_instance_count(self) -> None:
        names = standard_instance_names()
        self.assertEqual(len(names), 37)
        self.assertEqual(names[0], "cap41")
        self.assertEqual(names[-1], "cap134")

    def test_orlib_parser_roundtrip(self) -> None:
        sample_text = """
        2 3
        100 500.5
        120 400.0
        30
        60 90
        40
        80 50
        50
        100 70
        """
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cap_sample.txt"
            p.write_text(sample_text, encoding="utf-8")
            inst = parse_orlib_cap_file(p)

        self.assertEqual(inst.m, 2)
        self.assertEqual(inst.n, 3)
        self.assertEqual(inst.capacities, [100.0, 120.0])
        self.assertEqual(inst.fixed_costs, [500.5, 400.0])
        self.assertEqual(inst.demands, [30.0, 40.0, 50.0])
        self.assertEqual(inst.costs[0], [60.0, 80.0, 100.0])
        self.assertEqual(inst.costs[1], [90.0, 50.0, 70.0])

    def test_toy_8x25_context_greedy_and_ls(self) -> None:
        """Test on an 8-facility, 25-customer instance matching the PDF's real-world example."""
        for seed in range(5):
            inst = _make_random_instance(m=8, n=25, seed=seed, cap_slack=2.0)
            g1 = greedy_1_value_ratio(inst)
            g2 = greedy_2_hard_customers(inst)
            self.assertTrue(g1.feasible, msg=g1.message)
            self.assertTrue(g2.feasible, msg=g2.message)

            ls1 = local_search(inst, g1, include_swap=True)
            ls2 = local_search(inst, g2, include_swap=True)
            self.assertTrue(ls1.feasible, msg=ls1.message)
            self.assertTrue(ls2.feasible, msg=ls2.message)
            self.assertLessEqual(ls1.total_cost, g1.total_cost + 1e-6)
            self.assertLessEqual(ls2.total_cost, g2.total_cost + 1e-6)

            # Verify independent full cost recomputation matches LS reported cost
            ok1, _, f1, s1, t1, _ = evaluate_solution(inst, ls1.assign, ls1.open_facilities)
            ok2, _, f2, s2, t2, _ = evaluate_solution(inst, ls2.assign, ls2.open_facilities)
            self.assertTrue(ok1)
            self.assertTrue(ok2)
            self.assertAlmostEqual(ls1.total_cost, t1, places=6)
            self.assertAlmostEqual(ls1.fixed_cost, f1, places=6)
            self.assertAlmostEqual(ls1.service_cost, s1, places=6)
            self.assertAlmostEqual(ls2.total_cost, t2, places=6)
            self.assertAlmostEqual(ls2.fixed_cost, f2, places=6)
            self.assertAlmostEqual(ls2.service_cost, s2, places=6)

    def test_medium_50x50_delta_consistency(self) -> None:
        """Verify delta evaluation stays exact on OR-Library XIII-sized (50x50) instances."""
        inst = _make_random_instance(m=50, n=50, seed=123, cap_slack=2.5)
        for greedy_fn in (greedy_1_value_ratio, greedy_2_hard_customers):
            g = greedy_fn(inst)
            self.assertTrue(g.feasible, msg=g.message)
            ls = local_search(inst, g, include_swap=True)
            self.assertTrue(ls.feasible, msg=ls.message)
            self.assertLessEqual(ls.total_cost, g.total_cost + 1e-6)

            ok, _, _, _, t_exact, _ = evaluate_solution(inst, ls.assign, ls.open_facilities)
            self.assertTrue(ok)
            self.assertAlmostEqual(ls.total_cost, t_exact, places=5)

    def test_tiny_vs_exact_bruteforce(self) -> None:
        """Check heuristic feasibility and optimality bound against exhaustive optimum."""
        inst = _make_random_instance(m=3, n=6, seed=7, cap_slack=2.2)
        opt = _exact_bruteforce_tiny(inst)
        g1 = greedy_1_value_ratio(inst)
        g2 = greedy_2_hard_customers(inst)
        ls1 = local_search(inst, g1, include_swap=True)
        ls2 = local_search(inst, g2, include_swap=True)

        self.assertGreaterEqual(ls1.total_cost + 1e-6, opt)
        self.assertGreaterEqual(ls2.total_cost + 1e-6, opt)
        # Should get very close or optimal on tiny instance
        self.assertLessEqual(min(ls1.total_cost, ls2.total_cost), opt * 1.05)


if __name__ == "__main__":
    unittest.main()
