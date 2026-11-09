"""KnowledgeRecord: one agent's acquisition of one claim -- the r in H_i(t) =
{r : r.actor=i AND r.t_a<=t}. See docs/architecture.md Part 1, "Acquisition
evidence: H_i(t), and the derived factive K_i*(t)".

Now the full r = <r_id, i, c, t_a, o, e, s, d, mu, parents(r)>: `record_id`
is r_id, `parents` the provenance parents, and `channel` the channel the
claim arrived on. The legacy DiscreteEventScheduler leaves the new fields at
their defaults; the engine (simulator/engine/simulation.py) fills them and
mirrors every record into the live ProvenanceGraph.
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
    # Engine fields (simulator/engine/simulation.py). `channel` is the
    # communication channel the claim arrived on (email, call, meeting, chat,
    # news, records, direct, self); `record_id` names this record so a
    # message's authorizing evidence and the provenance DAG can cite it;
    # `parents` are the provenance parents of this acquisition (an act id
    # for testimony, record ids for a derivation, an event id for perception).
    channel: str | None = None
    record_id: str | None = None
    parents: tuple[str, ...] = ()
