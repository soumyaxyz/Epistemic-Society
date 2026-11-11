"""Invented names for generated scenarios: generic first and last names, rejecting any Enron
address (custodians and role-holding senders, when calibration/processed is available) and
custodian surnames, so no real Enron person appears."""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "calibration/processed"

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

DENYLIST = Path(__file__).with_name("enron_name_denylist.json")


def enron_names() -> tuple[set[str], set[str]]:
    """first.last local parts of every Enron address, and custodian surnames: from the committed snapshot, so
    names come out the same on every machine (the calibration files exist only where the corpus was parsed)."""
    if DENYLIST.exists():
        d = json.loads(DENYLIST.read_text())
        return set(d["locals"]), set(d["surnames"])
    return enron_names_from_files()


def enron_names_from_files() -> tuple[set[str], set[str]]:
    """The deny list from calibration/processed (python -m simulator.scenario.builders.names --refresh)."""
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


if __name__ == "__main__":
    import sys
    if "--refresh" in sys.argv:
        loc, sur = enron_names_from_files()
        DENYLIST.write_text(json.dumps({"note": json.loads(DENYLIST.read_text())["note"] if DENYLIST.exists() else "",
                                        "locals": sorted(loc), "surnames": sorted(sur)}, indent=0) + "\n")
        print(f"{len(loc)} locals, {len(sur)} surnames -> {DENYLIST}")
