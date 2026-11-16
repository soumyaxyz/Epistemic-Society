"""The society layer: every actor is one draw of a role archetype and a communication style.

docs/society_spec.md. Role (roles.py) = where a person sits in society: their context (an employer of some kind,
a household, a school, retirement), the channels and accounts they have, whom they can hand things to, and what
they are obliged to. Style (styles.py) = how this person personally handles communication, as a point on a few
tendency dimensions. conduct.py realizes role x style into one tendency vector per actor and hands that vector
to whichever executor runs the actor (full life loop or low-fidelity reactive agent); fidelity is an execution
choice, never part of the identity. Nothing here grants knowledge: tendencies decide when, how often, through
which channel and to whom a person acts; what they know and may assert stays with the ledger, provenance and
Auth_Lambda (simulator/engine/simulation.py).
"""
