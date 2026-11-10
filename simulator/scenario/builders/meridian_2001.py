"""Builder for meridian_2001: an Enron-shaped, entirely fictional 2001 energy-trading firm.

Meridian Gulf Energy Trading (Houston, August 2001) is invented, as are all
of its people, counterparties, banks, law firms, regulators' staff, vendors,
families and lists. Names are drawn from generic first/last-name lists and
rejected when they match any Enron address (custodians and the 4,868
role-holding senders, when calibration/processed is available) or a
custodian surname, so no real Enron person appears.

Shape (docs/calibration.md, "Enron-matched scenario"):
  K tracked mailboxes (high fidelity), spread over 12 departments, plus a
    few untracked key actors (department heads, executives) at high fidelity;
  thousands of low-fidelity contacts: internal staff, counterparties, banks,
    law firms, regulators' staff, vendors and services, family and friends;
  mailing lists (department and firm-wide) and automated broadcast senders;
  a sparse, partly one-way tracked-to-tracked network: directed ties drawn
    per ordered pair (within department p_in, across p_out), no automatic
    same-organization or reciprocal ties.

Run: python -m simulator.scenario.builders.meridian_2001 [--k 100] [--seed 0]
       [--out simulator/scenario/scenarios/meridian_2001.yaml]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "calibration/processed"
OUT = ROOT / "simulator/scenario/scenarios/meridian_2001.yaml"

FIRST = """Aaron Abigail Adam Adrian Alan Albert Alicia Allison Amanda Amber Andrea Angela Anita Anthony April
Arthur Audrey Barbara Beatrice Benjamin Bernard Beth Beverly Blake Bonnie Bradley Brenda Brent Brian Bridget
Bruce Caleb Calvin Cameron Carmen Carol Caroline Carrie Casey Catherine Cecilia Charles Charlotte Chester
Christina Claire Clara Clayton Clifford Colin Connie Corey Courtney Craig Crystal Curtis Cynthia Dale Dana Daniel
Darlene Darren Dean Deborah Denise Derek Diana Dolores Dominic Donald Donna Doris Douglas Dwight Edgar Edith Edward
Edwin Eileen Elaine Eleanor Elena Eli Elizabeth Ellen Elliot Emily Emma Eric Erin Ernest Esther Ethan Eugene Evan
Evelyn Faith Felicia Felix Fiona Florence Frances Francis Franklin Gail Garrett Gavin Gemma Geneva Georgia Gerald
Gilbert Gina Glenn Gloria Gordon Grace Grant Gregory Gwen Hannah Harold Harriet Harvey Hazel Heather Hector Helen
Henry Holly Howard Hugh Ian Irene Isaac Isabel Ivan Jacob Jacqueline Janet Jared Jason Jasmine Jeanne Jenna Jerome
Jessica Jillian Joan Joanna Joel Jonathan Jordan Josephine Joyce Judith Julia Julian June Justin Karen Katherine
Keith Kelly Kendra Kenneth Kristen Kyle Lance Laura Lauren Lawrence Leah Leonard Leslie Lillian Lincoln Linda
Lloyd Logan Lorraine Lucas Lucille Luke Lydia Lynn Malcolm Marcia Marcus Margaret Marian Marilyn Marion Marshall
Martha Martin Mason Matthew Maureen Maxine Megan Melanie Melissa Meredith Miles Miranda Mitchell Molly Monica Morgan
Myra Nadia Naomi Natalie Nathan Neil Nelson Nicole Noah Nolan Norma Norman Olive Oliver Oscar Owen Pamela Patricia
Paula Pauline Pearl Penelope Percy Philip Phyllis Preston Priscilla Quentin Rachel Ralph Ramona Randall Raymond
Rebecca Regina Renee Rhonda Rita Roberta Rodney Roger Roland Rosa Rosalind Ross Russell Ruth Sabrina Samantha Samuel
Sandra Seth Shannon Sharon Sheila Shirley Sidney Simon Sonia Spencer Stanley Stella Stuart Sylvia Tamara Teresa
Terrence Thelma Theodore Tiffany Trevor Troy Ursula Valerie Vanessa Vera Vernon Victor Victoria Vincent Viola
Virginia Wade Wallace Walter Wanda Warren Wendell Wesley Whitney Wilma Winston Yolanda Yvonne Zachary""".split()
LAST = """Abbott Acosta Alder Alvarado Ambrose Ames Archer Arnett Ashby Atwood Avery Babcock Bainbridge Baldwin
Barlow Barrows Bascom Beaumont Beckett Bellamy Benning Bergeron Bickford Blackwood Blevins Bonham Bowden Bradshaw
Bramley Brennan Brewster Brightwell Brockman Burgess Burnside Cabrera Calloway Carmody Carrington Castellano
Chamberlain Chandler Chatfield Cheney Clayborne Colbert Conley Corbett Cordova Covington Crandall Crenshaw
Cromwell Crowder Dalton Danforth Darby Delacroix Devlin Dillard Donnelly Dorsey Drummond Dunbar Eastman Eckert
Elkins Ellsworth Emerson Espinoza Fairbanks Falkner Farley Fenwick Finch Fitzgerald Fleming Forsythe Fowler
Franco Gallagher Galloway Garland Gentry Gilchrist Goodwin Granger Greer Griffith Haddock Halloran Hamlin
Hanley Harcourt Hargrove Harlow Hartwell Haskins Hathaway Hawthorne Hendrix Holloway Hopkins Huxley Ingram
Iverson Jarvis Jennings Kellogg Kendrick Kessler Kilgore Kingsley Kirkland Lacroix Langford Larkin Lawton Leland
Lindqvist Lockhart Lowry Lundgren Macias Maddox Mallory Marchetti Marlowe Mathers Maxwell McAllister McCready
Merriweather Mercado Middleton Montague Morrow Nash Neville Northcott Norwood Oakley Ogden Okafor Ortega Osgood
Pacheco Palmer Parrish Pemberton Penrose Pickering Pittman Prescott Quill Radcliffe Ramsey Rawlings Redmond
Renwick Ridley Rinaldi Rockwell Rosales Rowland Rutledge Salazar Sandoval Sawyer Selby Sheffield Sherwood
Shipley Sinclair Slater Southwick Spalding Stafford Stanton Stoddard Strickland Sutherland Swanson Talbot Tate
Thornton Tillman Townsend Trujillo Underhill Upton Valdez Vance Vickers Waddell Wakefield Wallis Warrick
Weatherby Wexler Whitfield Whitlock Wilder Winslow Woodruff Wycliffe Yardley Yates Zamora Zeller""".split()
# executives and other widely reported Enron names, rejected even without the local address files
DENY_SURNAMES = {"lay", "skilling", "fastow", "causey", "kopper", "glisan", "delainey", "whalley", "frevert",
                 "kean", "kaminski", "kitchen", "lavorato", "belden", "dasovich", "shackleton", "haedicke",
                 "buy", "derrick", "mcmahon", "sherriff", "watkins", "pai", "rice", "hirko", "mintz", "olson"}

DEPTS = {
    # dept: (title, roles of tracked staff, concerns, external contact mix {kind: median count})
    "gas_east": ("East gas trading", ["gas trader", "senior gas trader", "gas scheduler", "director, east gas"],
                 {"gas_trading": 0.9, "positions": 0.8, "scheduling": 0.6, "market_data": 0.6, "deals": 0.5},
                 {"counterparty": 10, "vendor": 1}),
    "gas_west": ("West gas trading", ["gas trader", "senior gas trader", "gas scheduler", "director, west gas"],
                 {"gas_trading": 0.9, "positions": 0.8, "scheduling": 0.6, "market_data": 0.6, "deals": 0.5},
                 {"counterparty": 10, "vendor": 1}),
    "power_east": ("East power trading", ["power trader", "real-time trader", "power analyst", "director, east power"],
                   {"power_trading": 0.9, "positions": 0.8, "market_data": 0.7, "regulatory": 0.3, "deals": 0.5},
                   {"counterparty": 9, "vendor": 1}),
    "power_west": ("West power trading", ["power trader", "real-time trader", "power analyst", "director, west power"],
                   {"power_trading": 0.9, "positions": 0.8, "market_data": 0.7, "regulatory": 0.5, "deals": 0.5},
                   {"counterparty": 9, "regulator": 1, "vendor": 1}),
    "origination": ("Origination", ["originator", "senior originator", "structuring associate", "vice president, origination"],
                    {"deals": 0.9, "contracts": 0.7, "credit": 0.4, "gas_trading": 0.4, "power_trading": 0.4},
                    {"counterparty": 14, "law_firm": 1, "bank": 1}),
    "risk": ("Risk management", ["risk analyst", "risk manager", "valuation analyst", "director, market risk"],
             {"risk": 0.9, "positions": 0.8, "market_data": 0.6, "finance": 0.5},
             {"vendor": 3, "bank": 1}),
    "credit": ("Credit", ["credit analyst", "credit manager", "collateral specialist", "director, credit"],
               {"credit": 0.9, "contracts": 0.6, "finance": 0.5, "deals": 0.4},
               {"counterparty": 8, "bank": 4}),
    "legal": ("Legal", ["senior counsel", "contracts attorney", "paralegal", "assistant general counsel"],
              {"legal": 0.9, "contracts": 0.9, "regulatory": 0.5, "deals": 0.4},
              {"law_firm": 6, "counterparty": 5}),
    "regulatory": ("Government and regulatory affairs", ["regulatory analyst", "director, regulatory affairs",
                                                         "state affairs manager", "regulatory counsel"],
                   {"regulatory": 1.0, "power_trading": 0.4, "legal": 0.5},
                   {"regulator": 7, "law_firm": 3, "consultant": 2}),
    "operations": ("Trading operations", ["settlements analyst", "confirmations specialist", "logistics coordinator",
                                          "operations manager"],
                   {"scheduling": 0.8, "contracts": 0.6, "finance": 0.6, "it": 0.3},
                   {"counterparty": 6, "vendor": 3}),
    "research": ("Research", ["research analyst", "quantitative analyst", "weather analyst", "director, research"],
                 {"market_data": 0.9, "risk": 0.6, "power_trading": 0.4, "gas_trading": 0.4},
                 {"vendor": 3, "consultant": 3}),
    "executive": ("Executive office", ["executive assistant", "chief of staff", "communications manager",
                                       "executive vice president"],
                  {"finance": 0.7, "hr": 0.5, "scheduling": 0.8, "deals": 0.4, "regulatory": 0.3},
                  {"bank": 3, "law_firm": 2, "consultant": 2, "vendor": 2}),
}
EXT_KINDS = {
    # kind: (group id, group name, n orgs, staff per org, org name parts, roles, concerns, rel type, tz pool)
    "counterparty": ("M2", "counterparties: utilities, producers, marketers, pipelines", 46, 14,
                     (["Cascade Ridge", "Pelican Bay", "Red Mesa", "Blue Heron", "Prairie Wind", "Copper Basin",
                       "Lone Pine", "Silver Creek", "Iron Range", "Granite Peak", "Bayou Verde", "Cumberland Gap",
                       "Shoal Point", "Tidewater", "Summit Hollow", "Juniper Flats", "Kestrel", "Ridgeline",
                       "Mesquite", "Northfork", "Amberfield", "Cedar Bluff", "Eagle Pass", "Harbor Light"],
                      ["Power", "Gas Marketing", "Energy", "Pipeline", "Utilities", "Resources"]),
                     ["trader", "scheduler", "marketer", "contracts manager", "credit manager", "settlements analyst"],
                     {"deals": 0.8, "gas_trading": 0.5, "power_trading": 0.5, "scheduling": 0.5, "contracts": 0.5},
                     "client", ["America/Chicago", "America/New_York", "America/Denver", "America/Los_Angeles"]),
    "bank": ("M3", "banks and lenders", 8, 9,
             (["First Bayou", "Commonwealth Trust", "Harbor National", "Westgate", "Continental Plains",
               "Atlantic Merchant", "Lakeshore", "Pinnacle"], ["Bank", "Capital"]),
             ["relationship manager", "credit officer", "trade finance analyst", "treasury sales"],
             {"credit": 0.8, "finance": 0.8, "deals": 0.4}, "vendor", ["America/New_York", "America/Chicago"]),
    "law_firm": ("M4", "outside law firms", 7, 9,
                 (["Hollis Grant", "Merritt Vale", "Corwin Ashe", "Pruitt Lane", "Sumner Hale", "Kirby Stroud",
                   "Talley Brooks"], ["LLP"]),
                 ["partner", "associate", "paralegal"], {"legal": 0.9, "contracts": 0.8, "regulatory": 0.5},
                 "vendor", ["America/Chicago", "America/New_York", "America/Los_Angeles"]),
    "regulator": ("M5", "regulators' staff", 5, 10,
                  (["Federal Energy Commission", "Texas Utility Board", "California Power Board",
                    "Eastern Grid Operator", "Western Grid Operator"], [""]),
                  ["staff analyst", "market monitor", "staff counsel", "tariff analyst"],
                  {"regulatory": 1.0, "power_trading": 0.4}, "regulator",
                  ["America/New_York", "America/Chicago", "America/Los_Angeles"]),
    "vendor": ("M6", "vendors and services", 22, 6,
               (["Statline", "Gridview", "Polaris", "Keystone", "Meridian Travel Partners", "Brightline",
                 "Quanta Data", "Northstar Courier", "Clearwater", "Ironclad Systems", "Peregrine"],
                ["Data", "Software", "Services", "Systems"]),
               ["account manager", "support engineer", "sales representative", "billing specialist"],
               {"it": 0.7, "market_data": 0.5, "travel": 0.4, "finance": 0.3}, "vendor",
               ["America/Chicago", "America/New_York"]),
    "consultant": ("M6", "vendors and services", 6, 5,
                   (["Halvorsen", "Wray & Pike", "Larchmont", "Ostrander"], ["Consulting", "Advisors"]),
                   ["consultant", "economist", "principal"], {"regulatory": 0.6, "market_data": 0.6, "risk": 0.4},
                   "vendor", ["America/New_York", "America/Chicago"]),
}
TOPICS = ["gas_trading", "power_trading", "positions", "market_data", "deals", "contracts", "credit", "risk",
          "legal", "regulatory", "scheduling", "finance", "hr", "it", "travel", "family", "personal", "sports",
          "social"]
NOUNS = {"gas_trading": ["the gas position sheet", "the basis curve", "today's gas deal list"],
         "power_trading": ["the power position report", "the real-time schedule", "the forward curve update"],
         "positions": ["the P&L summary", "the position limits report"], "market_data": ["the weather outlook",
         "the storage estimate", "the price survey"], "deals": ["the term sheet", "the deal ticket", "the bid list"],
         "contracts": ["the master agreement draft", "the confirmation", "the amendment"],
         "credit": ["the credit line request", "the collateral call", "the exposure report"],
         "risk": ["the VaR report", "the stress test results"], "legal": ["the redline", "the memo on the dispute"],
         "regulatory": ["the comments draft", "the filing summary", "the tariff notes"],
         "scheduling": ["the nomination list", "the pipeline schedule"], "finance": ["the budget numbers",
         "the expense report"], "hr": ["the review form", "the offer letter"], "it": ["the access request"],
         "travel": ["the itinerary"]}


def enron_names() -> tuple[set[str], set[str]]:
    """first.last local parts of every Enron address on file, and custodian surnames."""
    locs, surnames = set(), set()
    pat = re.compile(r"([a-z]+)\.([a-z]+)@enron\.com")
    for fn in ("enron_custodians.json", "enron_roles.json"):
        p = PROC / fn
        if p.exists():
            for a, b in pat.findall(p.read_text().lower()):
                locs.add(f"{a}.{b}")
                if fn == "enron_custodians.json":
                    surnames.add(b)
    return locs, surnames


class Names:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.locs, self.surn = enron_names()
        self.used: set[str] = set()
        self.last = [x for x in LAST if x.lower() not in self.surn | DENY_SURNAMES]

    def new(self) -> tuple[str, str]:
        for _ in range(10000):
            f, l = self.rng.choice(FIRST), self.rng.choice(self.last)
            key = f"{f}.{l}".lower()
            if key in self.locs or key in self.used:
                continue
            self.used.add(key)
            return f"{f} {l}", key.replace(".", "_")
        raise RuntimeError("name space exhausted")


def lognorm_int(rng, median: float, sigma: float, lo: int, hi: int) -> int:
    return int(min(max(round(median * math.exp(rng.gauss(0, sigma))), lo), hi))


def build(k: int = 100, seed: int = 0, n_internal_per_dept: int = 150, p_in: float = 0.07,
          p_out: float = 0.003, p_head: float = 0.8, n_hubs: int = 8, hub_out: int = 20) -> dict:
    rng = random.Random(seed)
    names = Names(rng)
    depts = list(DEPTS)
    agents, groups, lists, autos, claims, timeline = [], {}, [], [], [], []
    rel: dict[str, list[dict]] = {}
    meta: dict[str, dict] = {}

    def tie(a: str, b: str, typ: str, w: float) -> None:
        if a != b and not any(r["to"] == b for r in rel.setdefault(a, [])):
            rel[a].append({"to": b, "type": typ, "weight": round(w, 2)})

    # ---- high fidelity: department heads and executives (untracked key actors)
    heads = {}
    for d in depts:
        nm, aid = names.new()
        heads[d] = aid
        meta[aid] = {"id": aid, "name": nm, "org": "meridian", "department": d,
                     "role": f"head of {DEPTS[d][0].lower()}", "concerns": dict(DEPTS[d][2]),
                     "traits": {"initiation_rate": 0.25}}
    execs = []
    for role in ("chief executive officer", "chief operating officer", "chief financial officer"):
        nm, aid = names.new()
        execs.append(aid)
        meta[aid] = {"id": aid, "name": nm, "org": "meridian", "department": "executive", "role": role,
                     "concerns": {"finance": 0.8, "deals": 0.6, "regulatory": 0.5, "risk": 0.5},
                     "traits": {"initiation_rate": 0.2}}
    for d in depts:
        meta[heads[d]]["manager"] = execs[0] if d in ("executive", "legal", "regulatory") else execs[1]
    meta[execs[1]]["manager"] = meta[execs[2]]["manager"] = execs[0]

    # ---- tracked K
    per = {d: [] for d in depts}
    for i in range(k):
        d = depts[i % len(depts)]
        nm, aid = names.new()
        roles = DEPTS[d][1]
        senior = len(per[d]) == 0
        role = roles[-1] if senior else rng.choice(roles[:-1])
        conc = {t: round(min(1.0, max(0.1, w + rng.uniform(-0.15, 0.1))), 2) for t, w in DEPTS[d][2].items()}
        conc.update({"personal": round(rng.uniform(0.2, 0.6), 2), "family": round(rng.uniform(0.3, 0.9), 2),
                     "sports": round(rng.uniform(0.0, 0.6), 2)})
        mgr = heads[d] if senior or rng.random() < p_head else per[d][0]
        meta[aid] = {"id": aid, "name": nm, "tracked": True, "org": "meridian", "department": d, "role": role,
                     "manager": mgr, "concerns": conc,
                     "traits": {"initiation_rate": round(rng.uniform(0.15, 0.6), 3)}}
        per[d].append(aid)
    tracked = [a for d in depts for a in per[d]]

    # sparse, partly one-way tracked network: one draw per ordered pair
    for a in tracked:
        for b in tracked:
            if a == b:
                continue
            same = meta[a]["department"] == meta[b]["department"]
            if rng.random() < (p_in if same else p_out):
                tie(a, b, "colleague", rng.uniform(0.3, 0.8))
    # hubs: a few tracked people (assistants, desk heads, communications) who write to many others, one way
    for hb in rng.sample(tracked, min(n_hubs, len(tracked))):
        for b in rng.sample([x for x in tracked if x != hb], min(hub_out, len(tracked) - 1)):
            tie(hb, b, "colleague", rng.uniform(0.3, 0.6))
    for a in tracked + execs + list(heads.values()):
        for h in [*execs, *heads.values()]:
            if h != a and meta[a].get("manager") != h and rng.random() < 0.05:
                tie(a, h, "colleague", rng.uniform(0.2, 0.5))

    # ---- low fidelity: internal staff
    internal = {d: [] for d in depts}
    m1 = []
    for d in depts:
        for _ in range(n_internal_per_dept):
            nm, aid = names.new()
            role = rng.choice(["analyst", "associate", "assistant", "specialist", "coordinator", "manager",
                               "scheduler", "accountant"])
            conc = {t: round(w * rng.uniform(0.5, 1.0), 2) for t, w in DEPTS[d][2].items()}
            meta[aid] = {"id": aid, "name": nm, "department": d, "role": f"{role}, {DEPTS[d][0].lower()}",
                         "concerns": conc, "reactive": {"activity": round(math.exp(rng.gauss(0, 1.2)), 4),
                                                        "initiation_per_month": round(rng.uniform(0.5, 3.0), 2)}}
            internal[d].append(aid)
            m1.append(aid)
    groups["M1"] = {"id": "M1", "name": "Meridian staff outside the tracked set", "kind": "people", "org": "meridian",
                    "fidelity": "low", "members": m1}

    # ---- low fidelity: external organizations
    orgs = [{"id": "meridian", "name": "Meridian Gulf Energy Trading", "domain": "meridiangulf.example",
             "departments": depts}]
    ext: dict[str, list[str]] = {}
    gm: dict[str, list[str]] = {}
    for kind, (gid, gname, n_org, staff, (pa, pb), roles, conc, _rt, tzs) in EXT_KINDS.items():
        made = set()
        for j in range(n_org):
            for _ in range(50):
                oname = pa[j % len(pa)] if kind == "regulator" else f"{rng.choice(pa)} {rng.choice(pb)}".strip()
                if oname not in made:
                    break
            made.add(oname)
            oid = re.sub(r"[^a-z0-9]+", "_", oname.lower()).strip("_")
            dom = oid.replace("_", "") + (".example.gov" if kind == "regulator" else ".example")
            orgs.append({"id": oid, "name": oname, "domain": dom})
            tz = rng.choice(tzs)
            for _ in range(lognorm_int(rng, staff, 0.4, 3, 3 * staff)):
                nm, aid = names.new()
                meta[aid] = {"id": aid, "name": nm, "org": oid, "role": rng.choice(roles), "timezone": tz,
                             "concerns": {t: round(w * rng.uniform(0.5, 1.0), 2) for t, w in conc.items()},
                             "reactive": {"activity": round(math.exp(rng.gauss(0, 1.2)), 4),
                                          "initiation_per_month": round(rng.uniform(0.3, 2.0), 2)}}
                ext.setdefault(kind, []).append(aid)
                gm.setdefault(gid, []).append(aid)
                meta[aid]["_org_peers"] = oid
        groups.setdefault(gid, {"id": gid, "name": gname, "kind": "institution_staff", "fidelity": "low",
                                "members": []})
    by_org: dict[str, list[str]] = {}
    for aid, m in meta.items():
        if m.get("_org_peers"):
            by_org.setdefault(m["_org_peers"], []).append(aid)

    # ---- contacts of the high-fidelity agents
    rtype = {k: v[7] for k, v in EXT_KINDS.items()}
    fam_members = []
    vendors_with_invoice = []
    for a in tracked + list(heads.values()) + execs:
        d = meta[a]["department"]
        n_int = lognorm_int(rng, 22 if a in tracked else 30, 0.7, 4, 120)
        own = internal[d]
        other = [x for dd in depts if dd != d for x in internal[dd]]
        for x in rng.sample(own, min(len(own), int(n_int * 0.8))) + rng.sample(other, min(len(other), int(n_int * 0.2))):
            w = rng.betavariate(2, 4) + 0.1
            tie(a, x, "colleague", w)
            tie(x, a, "colleague", w * rng.uniform(0.6, 1.2))
        for kind, med in DEPTS[d][3].items():
            pool = ext.get(kind, [])
            n = lognorm_int(rng, med, 0.6, 0, len(pool))
            for x in rng.sample(pool, n):
                w = rng.betavariate(2, 3) + 0.05
                tie(a, x, rtype[kind], w)
                tie(x, a, "vendor" if rtype[kind] == "client" else ("regulated" if kind == "regulator" else "client"),
                    w * rng.uniform(0.6, 1.2))
                if kind == "vendor" and rng.random() < 0.08:
                    vendors_with_invoice.append((x, a))
        if a in tracked:  # family and friends (each person's own)
            for _ in range(lognorm_int(rng, 3, 0.5, 1, 8)):
                nm, fid = names.new()
                fam = rng.random() < 0.55
                meta[fid] = {"id": fid, "name": nm, "role": rng.choice(
                    ["teacher", "nurse", "student", "retired", "engineer", "sales manager", "homemaker",
                     "accountant", "attorney", "contractor"]),
                    "city": rng.choice(["Houston", "Austin", "Dallas", "San Antonio", "New Orleans", "Denver"]),
                    "concerns": {"family": 0.9, "personal": 0.8, "sports": round(rng.uniform(0, 0.8), 2),
                                 "social": 0.7},
                    "schedule": {"work": "08:00-17:00", "sleep": "23:00-06:30", "days": "Mon-Fri"},
                    "reactive": {"activity": round(math.exp(rng.gauss(0.5, 1.0)), 4),
                                 "initiation_per_month": round(rng.uniform(1.0, 4.0), 2)}}
                w = 0.9 if fam else 0.7
                tie(a, fid, "family" if fam else "friend", w)
                tie(fid, a, "family" if fam else "friend", w)
                fam_members.append(fid)
    groups["M7"] = {"id": "M7", "name": "family and friends", "kind": "people", "fidelity": "low",
                    "members": fam_members}
    # low-fidelity peers inside their own organization (co-recipients of what they initiate)
    for members in [*by_org.values(), *internal.values()]:
        for x in members:
            for y in rng.sample(members, min(len(members) - 1, rng.choice([0, 1, 2, 3]))):
                tie(x, y, "colleague", rng.uniform(0.1, 0.3))
    for x, a in vendors_with_invoice:
        meta[x]["reactive"]["schedule"] = [{
            "every": "monthly", "day": rng.choice([1, 10, 15, 20]), "hour": 10, "to": [a],
            "content": f"Invoice no. {{n}} from {meta[x]['name']} ({next(o['name'] for o in orgs if o['id'] == meta[x]['org'])}), issued {{date}}",
            "topics": ["finance"], "category": "routine"}]

    # ---- mailing lists and broadcast senders
    def mklist(lid: str, name: str, subs: list[str]) -> None:
        lists.append({"id": lid, "name": name, "subscribers": sorted(set(subs))})
    for d in depts:
        subs = per[d] + [heads[d]] + internal[d]
        mklist(f"list_{d}", f"{DEPTS[d][0]} (all)", subs)
        # a few people post to their department list; everyone in the department receives it
        posters = [a for a in per[d] if rng.random() < 0.3] + rng.sample(internal[d], min(8, len(internal[d])))
        for a in posters:
            tie(a, f"list_{d}", "list", rng.uniform(0.05, 0.2))
    everyone = tracked + list(heads.values()) + execs + m1
    mklist("list_all_houston", "Meridian Houston (all employees)", everyone)
    mklist("list_traders", "Meridian traders", [a for d in depts if "trading" in d for a in per[d] + internal[d][:20]])
    for a in execs:
        tie(a, "list_all_houston", "list", 0.3)
    autos = [
        {"id": "corp_communications", "name": "Meridian Corporate Communications", "rules": [
            {"type": "periodic", "to": ["list_all_houston"], "days": "Tue", "hour": 9.5,
             "content": "Meridian News no. {n} ({date}): company announcements and events", "topics": ["hr"],
             "category": "routine"}]},
        {"id": "it_helpdesk", "name": "Meridian IT Help Desk", "rules": [
            {"type": "periodic", "to": ["list_all_houston"], "days": "Fri", "hour": 16,
             "content": "Scheduled maintenance notice no. {n} for the weekend of {date}", "topics": ["it"],
             "category": "routine"}]},
        {"id": "market_wire", "name": "Gulf Energy Market Wire", "rules": [
            {"type": "periodic", "to": ["list_traders"], "days": "Mon-Fri", "hour": 6.75,
             "content": "Morning gas and power price survey no. {n} for {date}", "topics": ["market_data"],
             "category": "market"}]},
        {"id": "risk_reports", "name": "Meridian Risk Reporting", "rules": [
            {"type": "periodic", "to": per["risk"] + per["gas_east"][:2] + per["power_west"][:2] + execs,
             "days": "Mon-Fri", "hour": 7.5, "content": "Daily position and VaR report no. {n} ({date})",
             "topics": ["risk", "positions"], "category": "routine"}]},
        {"id": "hr_benefits", "name": "Meridian Human Resources", "rules": [
            {"type": "periodic", "to": ["list_all_houston"], "days": "Mon", "hour": 11,
             "content": "Benefits reminder no. {n} ({date}): open enrollment questions go to HR", "topics": ["hr"],
             "category": "routine"}]},
    ]

    # ---- world content, commitments, timeline
    claims = [
        {"id": "F-WEST-POS", "content": "Meridian is long western power for the third quarter", "topics":
         ["power_trading", "positions"], "category": "market"},
        {"id": "F-STORAGE", "content": "Meridian holds 12 Bcf of leased gas storage in Louisiana", "topics":
         ["gas_trading", "positions"], "category": "market"},
        {"id": "F-CREDIT-POLICY", "content": "Counterparties below investment grade must post collateral within two days",
         "topics": ["credit", "contracts"], "category": "regulatory"},
        {"id": "F-REORG", "content": "Meridian will merge the east and west gas desks in October", "topics":
         ["gas_trading", "hr"], "category": "routine", "protected": "personnel_plan"},
        {"id": "F-BUDGET", "content": "Department budgets for 2002 are due to finance on August 31", "topics":
         ["finance"], "category": "routine"},
    ]
    for d, ids in per.items():
        for a in ids:
            know = {"gas_east": ["F-STORAGE"], "gas_west": ["F-STORAGE"], "power_west": ["F-WEST-POS"],
                    "power_east": ["F-WEST-POS"], "credit": ["F-CREDIT-POLICY"], "risk": ["F-WEST-POS", "F-STORAGE"],
                    "executive": ["F-REORG", "F-BUDGET"]}.get(d, [])
            if a == per[d][0]:
                know = know + ["F-BUDGET"]
            if know:
                meta[a]["knowledge"] = know
            if rng.random() < 0.5:
                meta[a]["recurring"] = [{"id": "weekly_report", "description": f"Weekly {DEPTS[d][0].lower()} report",
                                         "weekday": "Fri", "hour": 15, "counterpart": meta[a]["manager"],
                                         "topics": [next(iter(DEPTS[d][2]))], "weight": 0.6}]
            meta[a]["personal_facts"] = [{"id": f"P-{a.upper()}", "content": f"{meta[a]['name'].split()[0]} " + rng.choice(
                ["is taking the family to Galveston over Labor Day", "is training for a fall marathon",
                 "just bought a house in the Heights", "has a daughter starting kindergarten",
                 "is coaching a Little League team", "is taking evening MBA classes"]),
                "topics": ["personal"]}]
    credit_lead = next(x for x in ext["counterparty"] if meta[x]["role"] == "credit manager")
    cp_org = meta[credit_lead]["org"]
    cp_name = next(o["name"] for o in orgs if o["id"] == cp_org)
    timeline = [
        {"id": "ev-west-spike", "at": "2001-08-08T08:00", "category": "market", "severity": 0.5, "scope": "nation",
         "topics": ["power_trading", "market_data"], "channel": "news",
         "claims": [{"id": "N-WEST-SPIKE", "content": "Western power prices jump on a heat wave across the Southwest"}]},
        {"id": "ev-storage-report", "at": "2001-08-09T09:30", "category": "market", "severity": 0.3, "scope": "nation",
         "topics": ["gas_trading", "market_data"], "channel": "news",
         "claims": [{"id": "N-STORAGE-AUG9", "content": "The weekly storage report shows a larger than expected gas injection"}]},
        {"id": "ev-budget-memo", "at": "2001-08-13T08:30", "category": "routine", "severity": 0.2, "scope": "org",
         "orgs": ["meridian"], "teams": [], "topics": ["finance"], "channel": "org",
         "claims": [{"id": "O-BUDGET-MEMO", "content": "Finance memo: 2002 budget templates are on the shared drive"}]},
        {"id": "ev-commission-order", "at": "2001-08-15T14:00", "category": "regulatory", "severity": 0.6,
         "scope": "nation", "topics": ["regulatory", "power_trading"], "channel": "news",
         "claims": [{"id": "N-COMMISSION-ORDER", "content": "The Federal Energy Commission extends price mitigation in western markets through next year"}]},
        {"id": "ev-cp-downgrade", "at": "2001-08-21T16:30", "category": "market", "severity": 0.6, "scope": "nation",
         "topics": ["credit", "deals"], "channel": "news", "promote": [credit_lead],
         "claims": [{"id": "N-CP-DOWNGRADE", "content": f"Ratings agencies cut {cp_name} below investment grade"}]},
        {"id": "ev-storm", "at": "2001-08-27T05:00", "category": "crisis", "severity": 0.7, "scope": "city",
         "places": ["Houston", "Gulf of Mexico"], "topics": ["gas_trading", "scheduling"], "channel": "news",
         "claims": [{"id": "N-STORM", "content": "A tropical storm in the Gulf shuts in offshore gas production and floods parts of Houston"}]},
        {"id": "ev-it-outage", "at": "2001-08-29T13:00", "category": "operations", "severity": 0.4, "scope": "org",
         "orgs": ["meridian"], "topics": ["it"], "channel": "org",
         "claims": [{"id": "O-IT-OUTAGE", "content": "The deal capture system is down until 6 pm; book trades on paper tickets"}]},
    ]
    tie(credit_lead, per["credit"][0], "client", 0.6)
    tie(per["credit"][0], credit_lead, "vendor", 0.6)
    scripted = [{"at": "2001-08-22T09:00", "from": credit_lead, "to": [per["credit"][0]], "speech_act": "request",
                 "claims": [], "topics": ["credit", "contracts"], "category": "market",
                 "task": {"noun": "a call to discuss collateral terms", "due": "2001-08-23T17:00", "effort": 1}}]

    # ---- assemble
    for aid, m in meta.items():
        m.pop("_org_peers", None)
        if rel.get(aid):
            m["relationships"] = rel[aid]
    hi = [meta[a] for a in tracked] + [meta[a] for a in [*heads.values(), *execs]]
    for gid in ("M2", "M3", "M4", "M5", "M6"):
        if gid in groups:
            groups[gid]["members"] = gm.get(gid, [])
    group_list = [{"id": "M0", "name": "department heads and executives (untracked, high fidelity)", "kind": "people",
                   "org": "meridian", "fidelity": "high",
                   "members": [meta[a] for a in [*heads.values(), *execs]]}]
    for gid in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"):
        g = groups.get(gid)
        if g:
            group_list.append({**{k: v for k, v in g.items() if k != "members"},
                               "members": [meta[a] for a in g["members"]]})
    group_list.append({"id": "M8", "name": "mailing lists", "kind": "list", "org": "meridian", "members": lists})
    group_list.append({"id": "M9", "name": "automated broadcast senders", "kind": "automated", "org": "meridian",
                       "members": autos})
    n_lofi = sum(len(g["members"]) for g in group_list if g.get("fidelity") == "low")
    spec = {
        "scenario": {"id": "meridian_2001", "name": "Meridian Gulf Energy Trading, August 2001",
                     "description": (f"Fictional Houston energy-trading firm in Enron's shape: {k} tracked mailboxes, "
                                     f"{len(heads) + len(execs)} untracked key actors at high fidelity, {n_lofi} "
                                     "low-fidelity contacts, mailing lists and broadcast senders. All names invented.")},
        "setting": {"place": "Houston, TX", "timezone": "America/Chicago", "start": "2001-08-06", "days": 30,
                    "warmup_days": 3, "holidays": ["2001-09-03"], "domain": "meridiangulf.example", "chat": False,
                    "personal_domain": "homemail.example.net", "observe": "tracked",
                    "auto_relationships": {"manager": True, "same_department": False, "same_org": False,
                                           "reciprocal": False}},
        "taxonomy": {"topics": {t: ({"nouns": NOUNS[t]} if t in NOUNS else {}) for t in TOPICS},
                     "categories": ["crisis", "market", "regulatory", "operations", "routine", "personal", "social"]},
        "organizations": orgs,
        "defaults": {"traits": {"initiation_rate": 0.35}},
        "agents": [meta[a] for a in tracked],
        "groups": group_list,
        "claims": claims,
        "timeline": timeline,
        "scripted": scripted,
        "generation": {"seed": 0, "decision": "rule", "writer": "template", "reader": "identity"},
        # options for the overlay when a run names a profile (--calibration enron_v1); none applied by default
        "calibration": {"moments_suffix": "_meridian"},
    }
    return spec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.scenario.builders.meridian_2001")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--internal-per-dept", type=int, default=150,
                    help="internal low-fidelity staff per department (Enron: about 75 internal non-custodian "
                         "correspondents per custodian)")
    ap.add_argument("--p-in", type=float, default=0.07, help="tracked tie probability per ordered pair, same department")
    ap.add_argument("--p-out", type=float, default=0.003, help="the same across departments")
    ap.add_argument("--hubs", type=int, default=8, help="tracked hubs with one-way ties to many tracked colleagues")
    ap.add_argument("--hub-out", type=int, default=20)
    ap.add_argument("--p-head", type=float, default=0.8,
                    help="share of tracked staff reporting to the (untracked) department head, not a tracked director")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    spec = build(a.k, a.seed, a.internal_per_dept, a.p_in, a.p_out, a.p_head, a.hubs, a.hub_out)
    from simulator.scenario.validator import validate
    errs = validate(spec)
    if errs:
        raise SystemExit("\n".join(errs[:20]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# Generated by python -m simulator.scenario.builders.meridian_2001 --k {a.k} --seed {a.seed} "
            f"--internal-per-dept {a.internal_per_dept} --p-in {a.p_in} --p-out {a.p_out} --p-head {a.p_head} "
            f"--hubs {a.hubs} --hub-out {a.hub_out}\n"
            "# Entirely fictional: firm, people, counterparties, lists. Do not edit by hand; rebuild.\n")
    a.out.write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True, width=200))
    n = {g["id"]: len(g["members"]) for g in spec["groups"]}
    print(json.dumps({"k": len(spec["agents"]), "groups": n, "orgs": len(spec["organizations"]),
                      "bytes": a.out.stat().st_size}))


if __name__ == "__main__":
    main()
