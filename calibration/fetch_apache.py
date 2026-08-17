"""Bulk-download Apache mailing-list archives (docs/dataset_audit.md's
documented mbox API), so the corpus stays reproducible-by-download rather
than committed.

    https://lists.apache.org/api/mbox.lua?list=<list>&domain=<project>.apache.org&d=YYYY-MM

One .mbox file per project-month, laid out to match the existing httpd-dev
sample that Phase 1 downloaded by hand:

    <out>/<project>-<list>/<list>_<project>_YYYY-MM.mbox

Resumable: a month whose file already exists non-empty is skipped, so an
interrupted run can be re-invoked with the same arguments. Months with no
traffic (or before a project's archive begins) return a near-empty body and
are recorded as empty rather than written, which is also how the script
discovers each project's real archive start without hardcoding it.

Deliberately sequential with a delay between requests -- this hits a
volunteer-run public service, and the whole download is a one-time cost.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://lists.apache.org/api/mbox.lua"

# dev@ lists across deliberately different registers: C/systems (httpd, apr),
# JVM data/ML (spark, flink, beam), distributed storage (cassandra, hbase,
# kafka), search (lucene, solr), Python (airflow), build/infra (maven, ant),
# web (tomcat). docs/dataset_audit.md wants register diversity; a single
# project cannot support the project-then-time split the partition contract
# requires.
DEFAULT_PROJECTS = (
    "httpd",
    "spark",
    "kafka",
    "lucene",
    "cassandra",
    "flink",
    "tomcat",
    "maven",
    "airflow",
    "beam",
    "hbase",
    "solr",
)

# A month with no messages still returns a few bytes of boilerplate; a real
# mbox month is far larger. Anything under this is treated as "no traffic".
EMPTY_THRESHOLD_BYTES = 200


def month_range(start: str, end: str) -> list[str]:
    start_y, start_m = (int(x) for x in start.split("-"))
    end_y, end_m = (int(x) for x in end.split("-"))
    months = []
    y, m = start_y, start_m
    while (y, m) <= (end_y, end_m):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return months


def fetch_month(project: str, list_name: str, month: str, timeout: int) -> bytes | None:
    url = f"{API}?list={list_name}&domain={project}.apache.org&d={month}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "epistemic-society-research/1.0 (academic corpus calibration)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"  ! {project} {month}: {exc}", file=sys.stderr)
        return None


def fetch_project(
    project: str,
    list_name: str,
    months: list[str],
    out_root: Path,
    delay: float,
    timeout: int,
) -> dict:
    project_dir = out_root / f"{project}-{list_name}"
    project_dir.mkdir(parents=True, exist_ok=True)

    stats = {"written": 0, "skipped": 0, "empty": 0, "failed": 0, "bytes": 0}
    for month in months:
        path = project_dir / f"{list_name}_{project}_{month}.mbox"
        if path.exists() and path.stat().st_size > 0:
            stats["skipped"] += 1
            continue

        body = fetch_month(project, list_name, month, timeout)
        time.sleep(delay)

        if body is None:
            stats["failed"] += 1
            continue
        if len(body) < EMPTY_THRESHOLD_BYTES:
            stats["empty"] += 1
            continue

        path.write_bytes(body)
        stats["written"] += 1
        stats["bytes"] += len(body)

    print(
        f"{project}-{list_name}: wrote {stats['written']}, skipped {stats['skipped']}, "
        f"empty {stats['empty']}, failed {stats['failed']}, "
        f"{stats['bytes'] / 1e6:.1f}MB",
        flush=True,
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects", default=",".join(DEFAULT_PROJECTS))
    parser.add_argument("--list", dest="list_name", default="dev")
    parser.add_argument("--start", default="2000-01", help="first month, YYYY-MM")
    parser.add_argument("--end", default="2026-08", help="last month, YYYY-MM")
    parser.add_argument("--out", type=Path, default=Path("data/raw/apache"))
    parser.add_argument("--delay", type=float, default=0.7, help="seconds between requests")
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()

    projects = [p.strip() for p in args.projects.split(",") if p.strip()]
    months = month_range(args.start, args.end)
    print(
        f"fetching {len(projects)} projects x {len(months)} months "
        f"({args.start}..{args.end}) -> {args.out}",
        flush=True,
    )

    totals = {"written": 0, "skipped": 0, "empty": 0, "failed": 0, "bytes": 0}
    for project in projects:
        stats = fetch_project(
            project, args.list_name, months, args.out, args.delay, args.timeout
        )
        for k in totals:
            totals[k] += stats[k]

    print(
        f"\nTOTAL: wrote {totals['written']} files, skipped {totals['skipped']}, "
        f"empty {totals['empty']}, failed {totals['failed']}, "
        f"{totals['bytes'] / 1e6:.1f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
