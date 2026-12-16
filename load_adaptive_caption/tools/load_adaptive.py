"""Load-adaptive draft-tree budget, after Uni-LaSpec Path II (arXiv:2611.01617).

Uni-LaSpec (Sec. III-D/E) verifies wide draft trees while the verifier is
memory-bound and narrows each request's candidates once the shared
verification forward becomes compute-bound. It locates that transition as the
knee W* of the measured verifier cost curve (Eq. 17) and schedules requests
under a per-step token budget (Fig. 6d).

The pinned EAGLE-1/EAGLE-2/ViSpec proposal code already keeps the B draft nodes
with the highest cumulative draft log-probability, which is a best-first,
prefix-closed tree (the paper's Eqs. 18-19). This module only chooses B for
each decode round from the number of active requests, so that the verify
forward stays near W* positions. Proposal, verification and acceptance code
are unchanged; under greedy decoding the emitted tokens are those of the
target model.

Differences from the paper, by design: the budget is split evenly across
active requests instead of admitting candidates by the per-candidate
threshold of Eq. (16); the drafter keeps its fixed depth, so drafting cost does
not shrink with B; and there is no separate linear-draft mode.
"""
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class TreeBudgetPolicy:
    """Choose draft nodes per request (root excluded) for one decode round.

    step_budget: target verifier query positions per shared forward (W*).
    max_nodes: nodes per request when the GPU is lightly loaded.
    min_nodes: floor per request. When active * (1 + min_nodes) exceeds
        step_budget, the forward is wider than the budget; that is recorded,
        not hidden.
    """
    step_budget: int
    max_nodes: int
    min_nodes: int = 1

    def __post_init__(self):
        if self.min_nodes < 1:
            raise ValueError("min_nodes must be at least 1 (pinned proposal code needs a nonempty tree)")
        if self.max_nodes < self.min_nodes:
            raise ValueError("max_nodes must be at least min_nodes")
        if self.step_budget < 1 + self.min_nodes:
            raise ValueError("step_budget must fit one request's root plus min_nodes")

    def nodes_for(self, active: int) -> int:
        if active < 1:
            raise ValueError("active request count must be positive")
        # Every request also verifies its root (pending) token.
        per_request = self.step_budget // active - 1
        return max(self.min_nodes, min(self.max_nodes, per_request))

    def metadata(self):
        return {"policy": "even_split_step_budget", "step_budget": self.step_budget,
                "max_nodes": self.max_nodes, "min_nodes": self.min_nodes}


def knee_width(costs: Mapping[int, float], *, epsilon: float, reference: int = 16) -> int:
    """Eq. (17): largest width W with C_ver(W) <= (1 + epsilon) * C_ver(reference).

    costs maps total verifier query positions W to measured verify latency.
    The paper uses reference width 16; epsilon must be chosen and reported by
    the caller.
    """
    if reference not in costs:
        raise ValueError(f"costs must include the reference width {reference}")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    if any(w < 1 or c <= 0 for w, c in costs.items()):
        raise ValueError("widths must be positive and costs strictly positive")
    limit = (1 + epsilon) * costs[reference]
    return max(w for w, c in costs.items() if c <= limit)


@dataclass(frozen=True)
class TableTreePolicy:
    """Draft nodes per request from a lookup table keyed by active request count.

    table: ((min_active, nodes), ...); the entry with the largest min_active not
    above the current active count applies. Built by measuring end-to-end
    tokens/s (drafting + verification) for several fixed tree sizes on
    calibration questions, so it accounts for drafting cost, which the
    even-split rule above ignores. A single entry gives a constant tree size.
    """
    table: tuple
    max_nodes: int
    label: str = "measured_table"

    def __post_init__(self):
        if not self.table:
            raise ValueError("table must not be empty")
        keys = [k for k, _ in self.table]
        if keys != sorted(keys) or len(set(keys)) != len(keys) or keys[0] != 1:
            raise ValueError("table keys must be increasing, unique and start at 1")
        if any(not 1 <= n <= self.max_nodes for _, n in self.table):
            raise ValueError("table nodes must be within [1, max_nodes]")

    @classmethod
    def constant(cls, nodes, max_nodes):
        return cls(((1, nodes),), max_nodes, "constant")

    def nodes_for(self, active: int) -> int:
        if active < 1:
            raise ValueError("active request count must be positive")
        return [n for k, n in self.table if k <= active][-1]

    def metadata(self):
        return {"policy": self.label, "table": {str(k): n for k, n in self.table},
                "max_nodes": self.max_nodes}
