"""KnowledgeRecord: one agent's acquisition of one claim -- the r in H_i(t) =
{r : r.actor=i AND r.t_a<=t}. See docs/architecture.md Part 1, "Acquisition
evidence: H_i(t), and the derived factive K_i*(t)".

Not yet the full r = <r_id, i, c, t_a, o, e, s, d, mu, parents(r)> -- `mode`
(perception/testimony/record access/derivation) is here; multi-parent
provenance (`parents(r)`) is still a single `source_event` string, deferred
to the provenance-DAG migration (docs/architecture.md Part 1, PLAN.md
Phase 4.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AcquisitionMode = Literal["perception", "testimony", "record_access", "derivation"]


@dataclass(frozen=True)
class KnowledgeRecord:
    agent_id: str
    fact_id: str
    learned_at: float
    source_event: str
    source_agent: str | None = None
    source_artifact: str | None = None
    confidence: float = 1.0
    mode: AcquisitionMode = "perception"
