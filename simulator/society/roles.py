"""Role archetypes and the population model that assigns them.

A role is where a person sits in society. Members of a modeled organization are employed there: their context
is the organization's archetype (simulator/scenario/org_archetypes.py), drawn per organization, department and
person as before. Everyone else (family members, friends) gets a role from the population model below, drawn
independently of their relative's organization: being married to a physician is a relationship, the spouse's
own role decides the spouse's day.

Role fields
  family     employed | self_employed | homemaker | student | school_student | retiree | unemployed
  context    the archetype whose settings describe the role's rhythm and volume (org_archetypes.ARCHETYPES)
  handoff    relationship types this role can hand a request or question to (affordance; () = nobody)
  accounts   which accounts the person has (work email only where the role has an employer)

Population model (evidence level in brackets; E1 measured on this population, E2 published statistics applied
to it, E3 author prior)
  relation of a family member to the tracked person they are tied to: spouse first with P = 0.55 (US adults
      25-64 currently married, ACS 2023) [E2]; the rest parents, siblings, adult children, teenage children,
      in the proportions below [E3]; friends (tie type friend) are friends
  role given relation: employment, retirement, homemaking and school enrolment by age band (BLS CPS 2023
      employment-population ratios; ACS 2023 school enrolment; ATUS household activities) [E2, rounded]
  occupation of an employed relative: ACS 2023 major occupation groups [E2]; a spouse shares the tracked
      person's group with extra probability HOMOGAMY (educational and occupational homogamy, Schwartz 2013,
      Annual Review of Sociology 39:451) [E2 direction, E3 size]
"""

from __future__ import annotations

import random

# occupation group -> (share of the employed, context archetype, hand-off types). ACS 2023, rounded.
OCCUPATIONS: dict[str, tuple[float, str, tuple[str, ...]]] = {
    "management_business": (0.18, "default", ("report", "colleague")),
    "professional_office": (0.14, "default", ("colleague",)),  # computing, engineering, science, legal, arts
    "education": (0.06, "school", ("colleague",)),
    "healthcare_practitioner": (0.06, "hospital", ("colleague", "report")),
    "healthcare_support": (0.03, "hospital", ("colleague",)),
    "service": (0.15, "service_shift", ("colleague",)),
    "sales_office": (0.19, "default", ("colleague",)),
    "construction_maintenance": (0.08, "field_shift", ("colleague",)),
    "production_transport": (0.11, "field_shift", ("colleague",)),
}
OCCUPATION_TITLE = {
    "management_business": ["operations manager", "accountant", "financial analyst", "project manager"],
    "professional_office": ["software engineer", "civil engineer", "paralegal", "graphic designer"],
    "education": ["high school teacher", "elementary school teacher", "school counselor"],
    "healthcare_practitioner": ["registered nurse", "pharmacist", "physical therapist", "physician"],
    "healthcare_support": ["medical assistant", "home health aide"],
    "service": ["restaurant manager", "chef", "hair stylist", "security officer"],
    "sales_office": ["sales representative", "office administrator", "bank teller", "insurance agent"],
    "construction_maintenance": ["electrician", "HVAC technician", "construction supervisor"],
    "production_transport": ["truck driver", "plant operator", "machinist", "logistics coordinator"],
}
# a modeled organization's archetype -> the occupation group of its staff (for homogamy)
ARCHETYPE_OCCUPATION = {"hospital": "healthcare_practitioner", "university": "education",
                        "government": "management_business", "law_firm": "professional_office",
                        "tech_software": "professional_office"}

NON_EMPLOYED: dict[str, dict] = {
    "homemaker": {"context": "household", "handoff": ("family",), "title": "stays home with the family"},
    "retiree": {"context": "retired", "handoff": ("family",), "title": "retired"},
    "student": {"context": "college", "handoff": ("family",), "title": "college student"},
    "school_student": {"context": "school_student", "handoff": ("family",), "title": "high school student"},
    "unemployed": {"context": "job_seeking", "handoff": ("family",), "title": "between jobs"},
    "self_employed": {"context": "self_employed", "handoff": ("family", "vendor", "client"),
                      "title": "runs a small business"},
}

# relation of a family member (after the spouse) [E3]
RELATIONS = {"parent": 0.30, "sibling": 0.30, "adult_child": 0.15, "teen_child": 0.10, "cousin_or_in_law": 0.15}
P_SPOUSE_FIRST = 0.55
# role family given relation [E2 rounded: BLS CPS 2023, ACS 2023]
ROLE_GIVEN_RELATION: dict[str, dict[str, float]] = {
    "spouse": {"employed": 0.66, "self_employed": 0.05, "homemaker": 0.14, "retiree": 0.08, "unemployed": 0.03,
               "student": 0.04},
    "parent": {"retiree": 0.65, "employed": 0.27, "self_employed": 0.04, "homemaker": 0.04},
    "sibling": {"employed": 0.74, "self_employed": 0.06, "homemaker": 0.06, "unemployed": 0.04, "student": 0.06,
                "retiree": 0.04},
    "cousin_or_in_law": {"employed": 0.70, "self_employed": 0.06, "homemaker": 0.07, "unemployed": 0.04,
                         "student": 0.05, "retiree": 0.08},
    "friend": {"employed": 0.74, "self_employed": 0.06, "homemaker": 0.06, "unemployed": 0.04, "student": 0.06,
               "retiree": 0.04},
    "adult_child": {"student": 0.40, "employed": 0.48, "unemployed": 0.12},
    "teen_child": {"school_student": 1.0},
}
HOMOGAMY = 0.35


def _pick(rng: random.Random, d: dict[str, float]) -> str:
    ks = sorted(d)
    return rng.choices(ks, [d[k] for k in ks])[0]


def employed_role(context: str, title: str, occupation: str | None = None,
                  handoff: tuple[str, ...] = ("report", "colleague")) -> dict:
    return {"family": "employed", "context": context, "handoff": tuple(handoff), "title": title,
            "occupation": occupation, "accounts": ("work_email", "personal_email", "phone")}


def org_member_role(arch: str, title: str) -> dict:
    """A member of a modeled organization: its archetype is the context."""
    return employed_role(arch, title, ARCHETYPE_OCCUPATION.get(arch))


def draw_relation(rng: random.Random, tie_type: str, first: bool) -> str:
    if tie_type == "friend":
        return "friend"
    if first and rng.random() < P_SPOUSE_FIRST:
        return "spouse"
    return _pick(rng, RELATIONS)


def draw_role(rng: random.Random, relation: str, anchor_occupation: str | None = None) -> dict:
    """A family member's or friend's own role, independent of the relative's organization (only a spouse's
    occupation leans toward the relative's group)."""
    fam = _pick(rng, ROLE_GIVEN_RELATION.get(relation, ROLE_GIVEN_RELATION["friend"]))
    if fam != "employed":
        r = NON_EMPLOYED[fam]
        return {"family": fam, "context": r["context"], "handoff": tuple(r["handoff"]), "title": r["title"],
                "occupation": None,
                "accounts": ("personal_email", "phone") if fam != "self_employed" else
                            ("work_email", "personal_email", "phone")}
    shares = {k: v[0] for k, v in OCCUPATIONS.items()}
    if relation == "spouse" and anchor_occupation in shares:
        tot = sum(shares.values())
        shares = {k: (1 - HOMOGAMY) * v / tot + (HOMOGAMY if k == anchor_occupation else 0.0)
                  for k, v in shares.items()}
    occ = _pick(rng, shares)
    _, ctx, hand = OCCUPATIONS[occ]
    return employed_role(ctx, rng.choice(OCCUPATION_TITLE[occ]), occ, hand)


# The role's side of living with bulk mail: context archetype -> (odds multiplier on opening a message that
# looks like bulk mail, multiplier on looks into the mail client's Other folder). What bulk-looking mail is
# worth depends on where a person sits: an academic's calls for papers, journal alerts and listservs are part
# of the job; a job seeker's leads arrive as alerts and recruiter mailings; a small business hears from
# customers and vendors through unknown and bulk addresses; shift work (clinical, field, service) leaves little
# desk time for any of it; teenagers barely use email (Pew Research Center, Teens and Technology 2022).
# Direction from those observations, sizes author priors [E3]. Contexts not listed: (1, 1).
INBOX: dict[str, tuple[float, float]] = {
    "university": (1.5, 1.3),
    "hospital": (0.7, 0.7),
    "field_shift": (0.7, 0.6),
    "service_shift": (0.7, 0.6),
    "retired": (1.4, 1.5),
    "household": (1.2, 1.3),
    "job_seeking": (1.8, 2.0),
    "self_employed": (1.3, 1.4),
    "college": (0.8, 0.7),
    "school_student": (0.6, 0.5),
}


def inbox_effect(context: str | None) -> tuple[float, float]:
    return INBOX.get(context or "", (1.0, 1.0))
