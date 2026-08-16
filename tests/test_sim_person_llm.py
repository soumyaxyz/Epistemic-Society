"""Regression test for the docs/architecture.md "silent-drop" rendering fix
(PLAN.md Phase 4.8): SimPerson._decide_llm must not let an unparseable
disclosure look identical to "chose not to disclose" — both used to produce
zero events. Exercises _decide_llm directly with a stubbed .act() so this
runs with no live LLM/network (see module docstring in sim_person.py).
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator


def _make_agent(act_results: list[dict]) -> SimPerson:
    TinyPerson.clear_agents()
    agent = SimPerson(
        "alice",
        "Alice",
        shares_with=["bob"],
        use_llm=True,
        fact_catalog={"F1": "the budget was cut"},
    )
    agent.think = lambda *_args, **_kwargs: None
    agent.act = lambda *_args, **_kwargs: act_results
    return agent


def test_decide_llm_emits_send_message_when_fact_id_cited():
    agent = _make_agent(
        [{"action": {"type": "TALK", "target": "bob", "content": "heads up on F1"}}]
    )
    proposals = agent.decide({"F1"}, at_time=0.0)
    assert proposals == [
        {"type": "SEND_MESSAGE", "recipient": "bob", "claimed_facts": ["F1"], "delay": 30.0}
    ]


def test_decide_llm_logs_unparseable_disclosure_instead_of_dropping_it():
    """The exact known limitation from docs/architecture.md: the model TALKs
    to a valid recipient about something it just learned but cites no
    fact-ID token. This must not be indistinguishable from silence."""
    agent = _make_agent(
        [
            {
                "action": {
                    "type": "TALK",
                    "target": "bob",
                    "content": "did you hear about the budget thing?",
                }
            }
        ]
    )
    proposals = agent.decide({"F1"}, at_time=0.0)
    assert proposals == [
        {
            "type": "UNPARSEABLE_DISCLOSURE",
            "recipient": "bob",
            "raw_content": "did you hear about the budget thing?",
        }
    ]


def test_decide_llm_drops_actions_to_unknown_recipients_silently():
    """Unchanged behavior: a target outside shares_with was never a valid
    disclosure candidate in the first place, so this isn't the ambiguous
    "restraint vs. extraction failure" case the fix addresses."""
    agent = _make_agent(
        [{"action": {"type": "TALK", "target": "zeke", "content": "re F1"}}]
    )
    assert agent.decide({"F1"}, at_time=0.0) == []


def test_scheduler_logs_dropped_proposal_without_raising():
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    agent = _make_agent(
        [{"action": {"type": "TALK", "target": "bob", "content": "no id here"}}]
    )
    world.register_agent("alice")
    world.register_agent("bob")
    scheduler = DiscreteEventScheduler(world, ledger, validator, {"alice": agent})

    scheduler.dispatch_action(
        "alice",
        {"type": "UNPARSEABLE_DISCLOSURE", "recipient": "bob", "raw_content": "no id here"},
        at_time=5.0,
        causal_parent="discover-0",
    )

    assert scheduler.dropped_proposals == [
        {
            "agent_id": "alice",
            "recipient": "bob",
            "raw_content": "no id here",
            "at_time": 5.0,
            "causal_parent": "discover-0",
        }
    ]
    assert world.event_log == []  # dropped proposals are not world events, just logged
