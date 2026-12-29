import unittest

from src.greedy import greedy_1_value_ratio, greedy_1_v2_reassign, greedy_2_hard_customers
from src.ils import iterated_local_search
from src.instance import build_solution
from src.local_search import local_search
from src.repair import repair
from src.stress_test import make_tight_instance
from tests.test_sscflp import _make_random_instance


def _check(test, inst, sol):
    test.assertTrue(sol.feasible)
    load = [0.0] * inst.m
    for j, i in enumerate(sol.assign):
        load[i] += inst.demands[j]
    for i in range(inst.m):
        test.assertLessEqual(load[i], inst.capacities[i] + 1e-6)
    cost = sum(inst.fixed_costs[i] for i in set(sol.assign))
    cost += sum(inst.costs[i][j] for j, i in enumerate(sol.assign))
    test.assertAlmostEqual(cost, sol.total_cost, places=4)


class ImprovementTests(unittest.TestCase):
    def test_greedy_1_v2_feasible(self):
        for seed in range(20):
            inst = _make_random_instance(6, 20, seed, 2.0)
            _check(self, inst, greedy_1_v2_reassign(inst))

    def test_exchange_never_worsens_start(self):
        for seed in range(20):
            inst = _make_random_instance(6, 20, seed, 1.5)
            start = greedy_2_hard_customers(inst)
            if start.feasible:
                out = local_search(inst, start, use_exchange=True)
                _check(self, inst, out)
                self.assertLessEqual(out.total_cost, start.total_cost + 1e-6)

    def test_ils_reproducible_and_not_worse_than_ls(self):
        inst = _make_random_instance(6, 20, 3, 1.8)
        start = greedy_2_hard_customers(inst)
        base = local_search(inst, start, use_exchange=True)
        a = iterated_local_search(inst, start, iterations=20, seed=42)
        b = iterated_local_search(inst, start, iterations=20, seed=42)
        _check(self, inst, a)
        self.assertEqual(a.assign, b.assign)
        self.assertLessEqual(a.total_cost, base.total_cost + 1e-6)

    def test_repair_output_is_valid(self):
        repaired = 0
        for seed in range(40):
            inst = make_tight_instance(8, 25, seed, 1.10)
            sol = greedy_1_value_ratio(inst)
            if sol.feasible:
                self.assertIs(repair(inst, sol), sol)
                continue
            out = repair(inst, sol)
            if out.feasible:
                repaired += 1
                _check(self, inst, out)
        self.assertGreater(repaired, 0)

    def test_tight_instance_slack(self):
        inst = make_tight_instance(8, 25, 0, 1.05)
        ratio = sum(inst.capacities) / sum(inst.demands)
        self.assertLessEqual(ratio, 1.05 + 1e-9)
        self.assertGreater(ratio, 1.04)


if __name__ == "__main__":
    unittest.main()
