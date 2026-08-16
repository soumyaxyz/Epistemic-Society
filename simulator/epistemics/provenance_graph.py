"""ProvenanceGraph: P_t, the typed multi-parent provenance DAG. See
docs/architecture.md Part 1, "Provenance as a typed DAG".

P_t = (V_W union V_O union V_H union V_B union V_U, E_P)

Nodes: world versions, observations, acquisitions, beliefs, assertions.
Typed edges: caused, delivered, observed, quoted, derived, supported,
retracted, superseded. Multiple parents preserve independent corroboration
-- if Bob hears the same claim from two independent sources, that claim's
acquisition node has two incoming edges, and invalidating one parent (a
retraction reaching one source) doesn't necessarily invalidate the node.
That's "survival of independent support" (E7, docs/evaluation_design.md),
and what `has_live_support` makes mechanically checkable instead of
aspirational.

Standalone, same status C_i(t)/B_i(t) had before this session gave them
live consumers: a real, tested graph structure, not yet wired into
DiscreteEventScheduler's live acquisition/belief pipeline (KnowledgeRecord
still carries a single `source_event` string, per docs/architecture.md's
Part 4 gap table). No current scenario has two independent sources for the
same claim, so wiring this in now would have no real case to exercise
beyond what's already proven standalone here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

NodeType = Literal["world_version", "observation", "acquisition", "belief", "assertion"]
EdgeType = Literal[
    "caused", "delivered", "observed", "quoted", "derived", "supported", "retracted", "superseded"
]


@dataclass(frozen=True)
class ProvenanceNode:
    node_id: str
    node_type: NodeType


@dataclass(frozen=True)
class ProvenanceEdge:
    edge_type: EdgeType
    source_id: str  # the parent / cause
    target_id: str  # the node this edge supports or produces


class ProvenanceGraph:
    def __init__(self) -> None:
        self._nodes: dict[str, ProvenanceNode] = {}
        self._invalidated: set[str] = set()
        self._parents: dict[str, list[ProvenanceEdge]] = defaultdict(list)

    def add_node(self, node_id: str, node_type: NodeType) -> None:
        if node_id in self._nodes:
            raise ValueError(f"node {node_id!r} already exists")
        self._nodes[node_id] = ProvenanceNode(node_id, node_type)

    def add_edge(self, edge_type: EdgeType, source_id: str, target_id: str) -> None:
        if source_id not in self._nodes:
            raise ValueError(f"unknown source node {source_id!r}")
        if target_id not in self._nodes:
            raise ValueError(f"unknown target node {target_id!r}")
        self._parents[target_id].append(ProvenanceEdge(edge_type, source_id, target_id))

    def parents(self, node_id: str) -> list[ProvenanceEdge]:
        return list(self._parents.get(node_id, []))

    def invalidate(self, node_id: str) -> None:
        """Mark a node as no longer a valid support source -- e.g. the node
        for a retraction event, or an acquisition whose source was itself
        invalidated. Never removes the node or its edges; provenance is
        never erased, only marked no-longer-live."""
        if node_id not in self._nodes:
            raise ValueError(f"unknown node {node_id!r}")
        self._invalidated.add(node_id)

    def is_valid(self, node_id: str) -> bool:
        return node_id not in self._invalidated

    def has_live_support(self, node_id: str, _visited: frozenset[str] = frozenset()) -> bool:
        """Does node_id have at least one path back to a root that isn't
        itself invalidated? A node with zero parents (a root observation or
        world version) supports itself, as long as it isn't invalidated.
        This is "survival of independent support": invalidating one parent
        path leaves the node supported as long as another independent path
        remains."""
        if not self.is_valid(node_id):
            return False
        parent_edges = self.parents(node_id)
        if not parent_edges:
            return True
        visited = _visited | {node_id}
        return any(
            edge.source_id not in visited and self.has_live_support(edge.source_id, visited)
            for edge in parent_edges
        )
