"""Data structures, OR-Library parser, and solution validator for SSCFLP."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SSCFLPInstance:
    """Single-Source Capacitated Facility Location Problem instance.

    Attributes:
        name: Instance identifier (e.g., "cap41").
        m: Number of candidate facilities (|I|).
        n: Number of customers (|J|).
        capacities: Capacity s_i for each facility i in 0..m-1.
        fixed_costs: Fixed opening cost f_i for each facility i in 0..m-1.
        demands: Demand d_j for each customer j in 0..n-1.
        costs: Service cost matrix c[i][j] for serving all of customer j's
            demand from facility i. Shape (m, n).
    """

    name: str
    m: int
    n: int
    capacities: list[float]
    fixed_costs: list[float]
    demands: list[float]
    costs: list[list[float]]

    @property
    def total_capacity(self) -> float:
        return sum(self.capacities)

    @property
    def total_demand(self) -> float:
        return sum(self.demands)

    @property
    def capacity_ratio(self) -> float:
        return self.total_capacity / self.total_demand if self.total_demand > 0 else float("inf")


@dataclass
class SSCFLPSolution:
    """Solution representation for SSCFLP."""

    instance_name: str
    method: str
    assign: list[int]
    open_facilities: list[bool]
    fixed_cost: float
    service_cost: float
    total_cost: float
    runtime_sec: float
    feasible: bool = True
    message: str = "OK"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_open(self) -> int:
        return sum(1 for is_open in self.open_facilities if is_open)


def parse_orlib_cap_file(path: str | Path, name: str | None = None) -> SSCFLPInstance:
    """Parse a standard OR-Library capacitated warehouse location file.

    Format (whitespace-separated tokens):
        m n
        s_1 f_1
        ...
        s_m f_m
        d_1 c_{1,1} c_{2,1} ... c_{m,1}
        ...
        d_n c_{1,n} c_{2,n} ... c_{m,n}
    """
    file_path = Path(path)
    tokens = file_path.read_text(encoding="utf-8").split()
    if len(tokens) < 2:
        raise ValueError(f"Invalid OR-Library file {file_path}: fewer than 2 tokens.")

    m = int(tokens[0])
    n = int(tokens[1])
    idx = 2

    expected_tokens = 2 + 2 * m + n * (1 + m)
    if len(tokens) != expected_tokens:
        raise ValueError(
            f"Token count mismatch in {file_path}: expected {expected_tokens} "
            f"(for m={m}, n={n}), got {len(tokens)}."
        )

    capacities: list[float] = []
    fixed_costs: list[float] = []
    for _ in range(m):
        cap_tok = tokens[idx]
        if cap_tok.lower() == "capacity":
            raise ValueError(
                f"File {file_path} contains placeholder 'capacity' token; "
                "this parser handles the 37 standard instances (cap41-cap134)."
            )
        capacities.append(float(cap_tok))
        fixed_costs.append(float(tokens[idx + 1]))
        idx += 2

    demands: list[float] = []
    costs: list[list[float]] = [[0.0] * n for _ in range(m)]
    for j in range(n):
        demands.append(float(tokens[idx]))
        idx += 1
        for i in range(m):
            costs[i][j] = float(tokens[idx])
            idx += 1

    instance_name = name if name is not None else file_path.stem
    return SSCFLPInstance(
        name=instance_name,
        m=m,
        n=n,
        capacities=capacities,
        fixed_costs=fixed_costs,
        demands=demands,
        costs=costs,
    )


def evaluate_solution(
    inst: SSCFLPInstance,
    assign: list[int],
    open_facilities: list[bool] | None = None,
    tol: float = 1e-6,
) -> tuple[bool, str, float, float, float, list[bool]]:
    """Validate an SSCFLP solution and recompute exact costs from scratch.

    Returns:
        (is_feasible, message, fixed_cost, service_cost, total_cost, effective_open)
    """
    if len(assign) != inst.n:
        return (
            False,
            f"Expected {inst.n} assignments, got {len(assign)}",
            float("inf"),
            float("inf"),
            float("inf"),
            [False] * inst.m,
        )

    if open_facilities is None:
        effective_open = [False] * inst.m
        for i in assign:
            if 0 <= i < inst.m:
                effective_open[i] = True
    else:
        if len(open_facilities) != inst.m:
            return (
                False,
                f"Expected {inst.m} facility flags, got {len(open_facilities)}",
                float("inf"),
                float("inf"),
                float("inf"),
                [False] * inst.m,
            )
        effective_open = list(open_facilities)

    loads = [0.0] * inst.m
    service_cost = 0.0
    for j, i in enumerate(assign):
        if i < 0 or i >= inst.m:
            return (
                False,
                f"Customer {j} assigned to invalid facility {i}",
                float("inf"),
                float("inf"),
                float("inf"),
                effective_open,
            )
        if not effective_open[i]:
            return (
                False,
                f"Customer {j} assigned to closed facility {i}",
                float("inf"),
                float("inf"),
                float("inf"),
                effective_open,
            )
        loads[i] += inst.demands[j]
        service_cost += inst.costs[i][j]

    for i in range(inst.m):
        cap_rhs = inst.capacities[i] if effective_open[i] else 0.0
        if loads[i] > cap_rhs + tol:
            return (
                False,
                f"Facility {i} overloaded: load={loads[i]:.4f} > capacity={cap_rhs:.4f}",
                float("inf"),
                float("inf"),
                float("inf"),
                effective_open,
            )

    fixed_cost = sum(inst.fixed_costs[i] for i in range(inst.m) if effective_open[i])
    total_cost = fixed_cost + service_cost
    return (True, "OK", fixed_cost, service_cost, total_cost, effective_open)


def build_solution(
    inst: SSCFLPInstance,
    method: str,
    assign: list[int],
    runtime_sec: float,
    open_facilities: list[bool] | None = None,
    metadata: dict[str, Any] | None = None,
    tol: float = 1e-6,
) -> SSCFLPSolution:
    """Create a validated SSCFLPSolution object."""
    feasible, msg, f_cost, s_cost, t_cost, eff_open = evaluate_solution(
        inst, assign, open_facilities=open_facilities, tol=tol
    )
    return SSCFLPSolution(
        instance_name=inst.name,
        method=method,
        assign=list(assign),
        open_facilities=eff_open,
        fixed_cost=f_cost,
        service_cost=s_cost,
        total_cost=t_cost,
        runtime_sec=runtime_sec,
        feasible=feasible,
        message=msg,
        metadata=metadata or {},
    )


def standard_instance_names() -> list[str]:
    """Return the 37 standard OR-Library capacitated warehouse location names."""
    names: list[str] = []
    groups = [
        range(41, 45),
        [51],
        range(61, 65),
        range(71, 75),
        range(81, 85),
        range(91, 95),
        range(101, 105),
        range(111, 115),
        range(121, 125),
        range(131, 135),
    ]
    for group in groups:
        for num in group:
            names.append(f"cap{num}")
    return names


def instance_group(name: str) -> str:
    """Map an instance name like 'cap41' or 'cap134' to its problem-set group."""
    num = int(name.replace("cap", ""))
    mapping = {
        4: "IV (16×50)",
        5: "V (16×50)",
        6: "VI (16×50)",
        7: "VII (16×50)",
        8: "VIII (25×50)",
        9: "IX (25×50)",
        10: "X (25×50)",
        11: "XI (50×50)",
        12: "XII (50×50)",
        13: "XIII (50×50)",
    }
    return mapping.get(num // 10, f"Other ({name})")


def parse_capopt(path: str | Path) -> dict[str, float]:
    """Parse OR-Library capopt.txt (multi-source optimal reference values)."""
    result: dict[str, float] = {}
    file_path = Path(path)
    if not file_path.exists():
        return result
    for line in file_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("cap"):
            try:
                result[parts[0]] = float(parts[1])
            except ValueError:
                continue
    return result
