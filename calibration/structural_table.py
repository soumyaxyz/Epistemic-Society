"""Compact structural message tables for behavioral calibration (no text).

One row per de-duplicated message: id, split, sender, To and Cc separately,
UTC time, local hour/weekday, normalized-subject thread id, reply/forward
prefix, word count, and whether the sender is a custodian. Bodies are never
stored. These tables feed calibration/fit_structural.py (D_G-train only) and
simulator/evaluation/structural.py (D_G-dev, and D_final only in the sealed
run).

Enron: re-parsed from the raw maildir (data/raw/maildir) because the
processed corpus merges To and Cc and keeps only UTC time. Local time is
America/Chicago for every custodian (Enron's Houston headquarters; the raw
Date headers carry the mail server's Pacific offset, not the sender's zone).
Apache: streamed from calibration/processed/apache_messages.jsonl; mailing
list mail has a list address as its only recipient, so recipients, Cc and
graph statistics do not apply, and time stays UTC (contributors are global).

Custodians: Enron's 150 maildir owners, each resolved to the address that
dominates its sent folders (calibration/processed/enron_custodians.json);
only their sent mail is fully observed. Apache has no owners: every list
participant with an archetype counts.

Enron timestamps: Lotus Notes-era headers (zero seconds) are shifted against
the Outlook-era ones; `estimate_notes_shift` fits the shift on D_G-train and
applies it before local time is taken.

Run: python -m calibration.structural_table [--corpus enron|apache|both] [--workers 8]
Outputs (gitignored): calibration/processed/structural_{enron,apache}.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

from collections import Counter, defaultdict
from email.utils import parsedate_tz

import numpy as np

from calibration._mail_utils import clean_message_id, extract_addresses, extract_body, parse_timestamp
from calibration.parse_enron import derive_thread_id, normalize_subject

PROC = Path("calibration/processed")
MAILDIR = Path("data/raw/maildir")
ENRON_TZ = ZoneInfo("America/Chicago")
SENT_FOLDERS = {"sent", "sent_items", "_sent_mail", "sent_mail"}
_PREFIX = re.compile(r"^\s*(re|fw|fwd)\s*:", re.IGNORECASE)


def _status(subject: str) -> str:
    m = _PREFIX.match(subject or "")
    if not m:
        return "new"
    return "reply" if m.group(1).lower() == "re" else "forward"


_QUOTED = re.compile(r"-{3,}\s*(original message|forwarded by)|^\s*from:\s", re.IGNORECASE | re.MULTILINE)


def has_question(body: str) -> bool:
    """A question mark in the sender's own text: quoted lines and anything
    after an Original Message / Forwarded by / From: block are dropped."""
    m = _QUOTED.search(body or "")
    own = (body or "")[: m.start()] if m else (body or "")
    return any("?" in line for line in own.splitlines() if not line.lstrip().startswith(">"))


def _split_map(corpus: str) -> dict[str, str]:
    out = {}
    with (PROC / "partition_manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if f'"{corpus}"' not in line:
                continue
            d = json.loads(line)
            if d["source_corpus"] == corpus:
                out[d["message_id"]] = d["split"]
    return out


def _parse(path: str):
    try:
        with open(path, "rb") as f:
            msg = BytesParser(policy=policy.default).parsebytes(f.read())
        mid = clean_message_id(msg)
        frm = extract_addresses(msg, "from")
        ts = parse_timestamp(msg)
        if not mid or not frm or not ts:
            return None
        to = list(dict.fromkeys(extract_addresses(msg, "to")))
        cc = [a for a in dict.fromkeys(extract_addresses(msg, "cc")) if a not in to]
        subject = str(msg.get("subject", "")).strip()
        body = extract_body(msg)
        wall = parsedate_tz(str(msg.get("date", "")))
        sec0 = bool(wall and wall[5] == 0)
        return (path, mid, frm[0], to, cc, ts, subject, len(body.split()), sec0, has_question(body))
    except Exception:  # noqa: BLE001
        return None


def estimate_notes_shift(recs) -> int:
    """Hours to add to zero-seconds (Lotus Notes era) timestamps so their
    hour-of-day histogram aligns with the Outlook-era (nonzero seconds)
    histogram. Enron's Notes-converted Date headers are shifted relative to
    the true send time; the shift is the circular lag with maximal
    correlation, estimated on custodian-sent D_G-train mail only."""
    h0, h1 = np.zeros(24), np.zeros(24)
    for r in recs:
        if r["split"] != "G-train" or not r["custodian"]:
            continue
        (h0 if r["sec0"] else h1)[datetime.fromtimestamp(r["t"], timezone.utc).hour] += 1
    h0, h1 = h0 / max(h0.sum(), 1), h1 / max(h1.sum(), 1)
    best = max(range(-12, 13), key=lambda s: float(np.corrcoef(np.roll(h0, s), h1)[0, 1]))
    return int(best)


def estimate_season_shift(recs, shift: int) -> dict[str, int]:
    """Hours to add to zero-seconds (Notes-era) stamps in daylight-saving and in standard time, after the overall
    `shift`. A single shift cannot be right in both seasons when the conversion mishandled daylight saving: on
    custodian-sent D_G-train mail the standard-time weekday profile sits one hour earlier than the daylight-saving
    one (mean send hour 12.16 vs 13.21). The anchor is behavioural and internal to the corpus: the weekday lunch
    dip (the minimum of 11 AM-2 PM) falls at local noon; each season is moved by the whole hours that put it there.
    """
    prof = {True: np.zeros(24), False: np.zeros(24)}
    for r in recs:
        if r["split"] != "G-train" or not r["custodian"] or not r["sec0"]:
            continue
        loc = datetime.fromtimestamp(r["t"] + shift * 3600.0, timezone.utc).astimezone(ENRON_TZ)
        if loc.weekday() < 5:
            prof[bool(loc.dst())][loc.hour] += 1
    out = {}
    for dst, v in prof.items():
        out["dst" if dst else "std"] = 12 - (11 + int(np.argmin(v[11:15]))) if v.sum() else 0
    return out


def custodian_addresses(recs) -> dict[str, str]:
    """Maildir owner -> address: the most frequent sender among messages
    whose first copy sits in one of the owner's sent folders."""
    c: dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        for path in r.get("paths") or [r["path"]]:  # every copy's folder counts, so physical dedup keeps owners
            parts = Path(path).parts
            i = parts.index("maildir") if "maildir" in parts else -1
            if i < 0 or len(parts) < i + 3:
                continue
            owner, folder = parts[i + 1], parts[i + 2].lower()
            if folder in SENT_FOLDERS:
                c[owner][r["sender"]] += 1
    return {o: cnt.most_common(1)[0][0] for o, cnt in c.items() if cnt}


def physical_key(sender: str, t: datetime, to, cc, subject: str) -> tuple:
    """One physical send. Every maildir copy of a message (the sender's sent, sent_items, _sent_mail and
    all_documents folders, and each recipient's inbox) carries its own Message-ID, so Message-ID alone
    removes nothing; the copies agree on sender, Date (to the second), recipients and subject."""
    return (sender, int(t.timestamp()), tuple(sorted(to)), tuple(sorted(cc)), normalize_subject(subject))


def build_enron(workers: int, dedup: str = "physical") -> dict:
    split_of = _split_map("enron")
    files = sorted(str(p) for p in MAILDIR.rglob("*") if p.is_file())
    print(f"enron: {len(files)} raw files, {len(split_of)} manifest ids, dedup {dedup}", flush=True)
    seen: set[str] = set()
    first: dict[tuple, dict] = {}
    recs = []
    dup = Counter()
    with Pool(workers) as pool:
        for rec in pool.imap(_parse, files, chunksize=500):  # imap keeps sorted-path order (parse_enron's dedup rule)
            if rec is None:
                continue
            path, mid, sender, to, cc, ts, subject, nw, sec0, q = rec
            if mid in seen:
                dup["same_message_id"] += 1
                continue
            seen.add(mid)
            t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            if not 1998 <= t.year <= 2002:
                continue
            if dedup == "physical":
                k = physical_key(sender, t, to, cc, subject)
                if k in first:
                    keep = first[k]
                    keep["copies"] += 1
                    keep["paths"].append(path)
                    dup["physical_copy"] += 1
                    if split_of.get(mid) != keep["split"]:
                        dup["copy_split_disagrees"] += 1
                    continue
            recs.append({"id": mid, "split": split_of.get(mid), "sender": sender, "to": to, "cc": cc, "copies": 1,
                         "t": t.timestamp(), "thread": derive_thread_id(subject, mid), "status": _status(subject),
                         "n_words": nw, "q": q, "sec0": sec0, "path": path, "paths": [path]})
            if dedup == "physical":
                first[k] = recs[-1]
    print(f"enron: duplicates {dict(dup)}", flush=True)
    owners = custodian_addresses(recs)
    custodians = set(owners.values())
    for r in recs:
        r["custodian"] = r["sender"] in custodians
    shift = estimate_notes_shift(recs)
    season = estimate_season_shift(recs, shift)
    print(f"enron: {len(owners)} maildir owners, {len(custodians)} custodian addresses, notes shift {shift:+d} h, "
          f"season shifts {season}", flush=True)
    with (PROC / "structural_enron.jsonl").open("w", encoding="utf-8") as out:
        for r in recs:
            if r["sec0"]:
                r["t"] += shift * 3600.0
                dst = bool(datetime.fromtimestamp(r["t"], timezone.utc).astimezone(ENRON_TZ).dst())
                r["t"] += season["dst" if dst else "std"] * 3600.0
            loc = datetime.fromtimestamp(r["t"], timezone.utc).astimezone(ENRON_TZ)
            r["hour"], r["weekday"] = loc.hour, loc.weekday()
            del r["path"]
            r.pop("paths", None)
            out.write(json.dumps(r) + "\n")
    (PROC / "enron_custodians.json").write_text(json.dumps(owners, indent=1, sort_keys=True))
    print(f"enron: wrote {len(recs)} rows", flush=True)
    return {"rows": len(recs), "custodians": len(custodians), "notes_shift_h": shift, "season_shift_h": season,
            "dedup": dedup,
            "duplicates": dict(dup)}


def build_apache() -> None:
    roles = json.loads((PROC / "apache_roles.json").read_text())
    split_of = _split_map("apache")
    n = 0
    with (PROC / "apache_messages.jsonl").open(encoding="utf-8") as f, \
            (PROC / "structural_apache.jsonl").open("w", encoding="utf-8") as out:
        for line in f:
            d = json.loads(line)
            try:
                t = datetime.fromisoformat(d["timestamp"])
            except Exception:  # noqa: BLE001
                continue
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            if not 1995 <= t.year <= 2025:
                continue
            u = t.astimezone(timezone.utc)
            rec = d["recipients"] if isinstance(d["recipients"], list) else []
            out.write(json.dumps({
                "id": d["message_id"], "split": split_of.get(d["message_id"]), "sender": d["sender"],
                "to": rec, "cc": [], "t": u.timestamp(), "hour": u.hour, "weekday": u.weekday(),
                "thread": d["thread_id"], "status": _status(d.get("subject") or ""),
                "n_words": len((d.get("body") or "").split()), "q": has_question(d.get("body") or ""),
                "custodian": d["sender"] in roles}) + "\n")
            n += 1
    print(f"apache: wrote {n} rows", flush=True)
    return {"rows": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="both", choices=["enron", "apache", "both"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dedup", default="physical", choices=["physical", "message_id"],
                    help="physical: one row per send (copies across folders and mailboxes merged); "
                         "message_id: the pre-2026-11-12 table (every maildir copy a row)")
    a = ap.parse_args()
    from simulator.runlog import Run
    with Run("structural_table", vars(a), inputs=[PROC / "partition_manifest.jsonl"],
             manifest_path=Path(f"results/calibration/structural_table_{a.corpus}.manifest.json"), index=False) as run:
        if a.corpus in ("enron", "both"):
            run.metrics["enron"] = build_enron(a.workers, a.dedup)
        if a.corpus in ("apache", "both"):
            run.metrics["apache"] = build_apache()
        run.outputs = [p for p in (PROC / "structural_enron.jsonl", PROC / "structural_apache.jsonl") if p.exists()]


if __name__ == "__main__":
    main()
