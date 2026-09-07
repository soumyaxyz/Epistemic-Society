"""Adversarial development (PLAN.md item 2 of the user's 2026-09-07 4-item
plan via Laptop-ES): ratifies and implements
`docs/evaluation_design.md`'s "Adversarial development versus adversarial
evaluation" section, previously `[recommendation, not yet ratified]`.

**Ratified 2026-09-07.** The design doc's own resolution, adopted as-is:
"Train a throwaway development auditor on `D_G-dev` and use it to diagnose
and iterate on the generator during construction -- this is ordinary
dev-set use. Provided `D_G-dev` and `D_A-train` stay disjoint, the locked
auditor never sees generator-tuning data, and `D_final` stays sealed, the
final measurement remains honest; disclose that adversarial development
was used."

## The hard invariants this module exists to make hard to violate

1. **`D_G-dev` and `D_A-train` never mix.** The dev auditor trains/scores
   ONLY on `D_G-dev` (the generator's own held-out dev split). `D_A-train`
   is the LOCKED oracle's exclusive training data
   (`simulator/evaluation/source_oracle.py`'s `run_oracle`/
   `run_packet_oracle`, `docs/dataset_audit.md`) and must never be touched
   while iterating the generator -- doing so would let the generator
   directly optimize against the very data the final claim is measured
   against, which is exactly the circularity `docs/evaluation_design.md`
   rejects. `assert_dev_split` below raises rather than silently allowing
   a caller to pass `"A-train"` here.
2. **The locked auditor never sees generator-tuning data.** This module
   only ever imports `run_oracle`/`run_packet_oracle` for the DEV split;
   it never calls the locked-split versions itself. Any actual "how does
   the final generator do against the real oracle" measurement belongs in
   `source_oracle.py`/`extended_timeline_realization.py` directly, run
   ONCE, not looped from here.
3. **`D_final` stays sealed.** Nothing in this module or its callers reads
   the `final` partition. There is no `assert` for this one specifically
   because nothing here has a code path that could reach it -- `split`
   arguments are plumbed from this module's own DEV_SPLIT constant, not
   user input.
4. **Disclosure.** Every real dev-auditor iteration this module produces
   is expected to be logged (PLAN.md, `docs/evaluation_design.md`) as
   "found via adversarial development" -- the paper must state this was
   used, per the design doc's own resolution. This module's docstring and
   every call site are the source of that disclosure trail.

## What this module actually adds, versus just calling source_oracle.py directly

Nothing at the statistics level -- `run_dev_oracle`/`run_dev_packet_oracle`
are thin wrappers around the exact same `run_oracle`/`run_packet_oracle`
pipeline, just pinned to `DEV_SPLIT`. The value is purely disciplinary:
a single, obviously-named place that makes "iterate against dev, not
against the locked split" the path of least resistance, and that raises
loudly if a caller (a future agent, a copy-pasted script) tries to point
it at `A-train` or `final` instead.
"""

from __future__ import annotations

from pathlib import Path

from calibration.packetize import (
    Packet,
    build_real_group_packets,
    build_real_mailbox_packets,
)
from simulator.evaluation.source_oracle import (
    OracleResult,
    load_real_reference,
    run_oracle,
    run_packet_oracle,
    run_packet_oracle_text_only,
)

DEV_SPLIT = "G-dev"
LOCKED_SPLIT = "A-train"
SEALED_SPLIT = "final"


def assert_dev_split(split: str) -> None:
    if split != DEV_SPLIT:
        raise ValueError(
            f"adversarial_development.py must only ever use split={DEV_SPLIT!r} "
            f"(D_G-dev) -- got {split!r}. Using {LOCKED_SPLIT!r} here would let "
            f"generator iteration see the locked oracle's own training data "
            f"(exactly the circularity docs/evaluation_design.md's 'Adversarial "
            f"development versus adversarial evaluation' section rejects); using "
            f"{SEALED_SPLIT!r} would break the sealed-test discipline entirely."
        )


def load_dev_reference(messages_path: Path, manifest_path: Path, corpus: str, n: int, seed: int = 0) -> list[str]:
    """D_G-dev real text for the dev auditor -- the ONLY real-text loader
    this module exposes, pinned to DEV_SPLIT so a caller cannot accidentally
    request A-train/final through this module."""
    assert_dev_split(DEV_SPLIT)  # defensive -- protects a future edit that parameterizes this call
    return load_real_reference(messages_path, manifest_path, corpus, DEV_SPLIT, n, seed=seed)


def build_dev_mailbox_packets(messages_path: Path, manifest_path: Path, corpus: str, **kwargs) -> list[Packet]:
    """D_G-dev mailbox packets for the dev auditor -- see
    build_real_mailbox_packets' own docstring for why `split` is only
    ever passed as DEV_SPLIT from here, never elsewhere."""
    return build_real_mailbox_packets(messages_path, manifest_path, corpus, split=DEV_SPLIT, **kwargs)


def build_dev_group_packets(
    messages_path: Path, manifest_path: Path, dependency_groups_path: Path, corpus: str, **kwargs
) -> list[Packet]:
    return build_real_group_packets(
        messages_path, manifest_path, dependency_groups_path, corpus, split=DEV_SPLIT, **kwargs
    )


def run_dev_oracle(dev_real_texts: list[str], candidate_synthetic_texts: list[str], label: str) -> OracleResult:
    """Score a generator CANDIDATE against D_G-dev -- for iteration only.
    Never report this number as the paper's headline result; it is not
    the locked oracle and was not fit/evaluated under the frozen-test
    discipline. Label it as a dev-iteration result wherever it's logged."""
    return run_oracle(dev_real_texts, candidate_synthetic_texts, f"dev:{label}")


def run_dev_packet_oracle(
    dev_real_packets: list[Packet], candidate_synthetic_packets: list[Packet], label: str, *, text_only: bool = False
) -> OracleResult:
    fn = run_packet_oracle_text_only if text_only else run_packet_oracle
    return fn(dev_real_packets, candidate_synthetic_packets, f"dev:{label}")
