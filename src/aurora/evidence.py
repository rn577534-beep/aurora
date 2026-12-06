"""Evidence lineage graph for tracing claims to original sources.

The graph records dependency; it does not judge source credibility or truth.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from collections import defaultdict, deque


@dataclass(frozen=True)
class EvidenceNode:
    """A claim, observation, source, or derived report in an evidence graph."""

    node_id: str
    kind: str
    label: str
    source_id: str | None = None
    independence_group: str | None = None
    derived_from: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.node_id.strip() or not self.kind.strip() or not self.label.strip():
            raise ValueError("node_id, kind, and label must not be empty")
        if self.node_id in self.derived_from:
            raise ValueError("a node cannot derive from itself")


@dataclass
class EvidenceGraph:
    """Directed acyclic lineage graph; edges point from derived item to its inputs."""

    nodes: dict[str, EvidenceNode] = field(default_factory=dict)

    def add(self, node: EvidenceNode) -> None:
        if node.node_id in self.nodes:
            raise ValueError(f"duplicate evidence node: {node.node_id}")
        missing = [item for item in node.derived_from if item not in self.nodes]
        if missing:
            raise ValueError(f"unknown parent evidence nodes: {missing}")
        self.nodes[node.node_id] = node
        try:
            self._assert_acyclic()
        except ValueError:
            del self.nodes[node.node_id]
            raise

    def _assert_acyclic(self) -> None:
        # Since edges may only point to existing nodes, a cycle can only arise
        # through malformed externally constructed graphs; retain an explicit check.
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visiting:
                raise ValueError("evidence lineage must be acyclic")
            if node_id in visited:
                return
            visiting.add(node_id)
            for parent in self.nodes[node_id].derived_from:
                visit(parent)
            visiting.remove(node_id)
            visited.add(node_id)

        for key in self.nodes:
            visit(key)

    def independent_source_groups(self, node_ids: tuple[str, ...]) -> tuple[str, ...]:
        """Return unique declared independence groups behind selected evidence nodes."""
        groups: set[str] = set()
        for node_id in node_ids:
            if node_id not in self.nodes:
                raise ValueError(f"unknown evidence node: {node_id}")
            pending = [node_id]
            seen: set[str] = set()
            while pending:
                current = pending.pop()
                if current in seen:
                    continue
                seen.add(current)
                node = self.nodes[current]
                if node.independence_group:
                    groups.add(node.independence_group)
                if node.source_id:
                    groups.add(f"source:{node.source_id}")
                pending.extend(node.derived_from)
        return tuple(sorted(groups))

    def independence_report(self, node_ids: tuple[str, ...]) -> dict[str, object]:
        groups = self.independent_source_groups(node_ids)
        return {
            "evidence_node_ids": list(node_ids),
            "declared_independent_groups": list(groups),
            "independent_group_count": len(groups),
            "warning": (
                "Independence is based only on declared lineage/group metadata; "
                "it has not been independently verified."
            ),
        }

    def to_dict(self) -> dict[str, object]:
        return {"nodes": [asdict(node) for node in self.nodes.values()]}
