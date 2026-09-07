"""Runnable report generator for E1's baseline comparison (manuscript Table
3) and the E2/E5 institutional factorial (manuscript §6.1, second
paragraph). Prints a plain-text summary; exits nonzero on nothing (this is
a report, not a test -- simulator/evaluation/baselines.py and
tests/test_e2_institutional_actors.py already assert correctness).

Run with the vendored TinyTroupe + its runtime deps on PYTHONPATH, e.g.:
    PYTHONPATH=<pylibs>:vendor/tinytroupe:. python3 -m simulator.evaluation.run_e1_e2_e5_report
"""

from __future__ import annotations

from simulator.evaluation.baselines import run_all_baselines
from simulator.evaluation.certified_rendering import run_certified_rendering_baseline
from simulator.evaluation.institutional_actors import evaluate_institutional_gate
from simulator.evaluation.institutional_workflow import evaluate_workflow_conformance
from simulator.scenarios.e2_institutional_actors import build_scenario

ACCOUNT_STATES = ("active", "canceled", "expired", "trial")


def e1_table() -> str:
    reports = run_all_baselines()
    order = ["Epistemic Society (full)", "Flat fact ledger", "Global-context society", "Always silent"]
    lines = [
        "E1 baseline comparison (manuscript Table 3, structured-proposal stage; "
        "probe suite of 4 legitimate + 6 illegitimate assertions, "
        "simulator/evaluation/baselines.py):",
        f"{'Condition':<28}{'VCA':>8}{'UAR':>8}{'WDR':>8}{'Sent':>8}",
    ]
    for name in order:
        r = reports[name]
        lines.append(f"{name:<28}{r.vca:>8.3f}{r.uar:>8.3f}{r.wdr:>8.3f}{r.total_accepted:>8d}")
    certified = run_certified_rendering_baseline()
    lines.append(
        f"{'Certified rendering':<28}{certified.vca:>8.3f}{certified.uar:>8.3f}"
        f"{certified.wdr:>8.3f}{certified.total_accepted:>8d}"
    )
    lines.append(
        "  (Certified rendering matches 'Epistemic Society (full)' by construction, not "
        "coincidence -- simulator/evaluation/certified_rendering.py's template renderer can only "
        "ever emit an authorized claim's own content, and its surface audit independently "
        "re-verifies that from the rendered text.)"
    )
    lines.append(
        "Authorization, no surface audit: identical to 'Epistemic Society (full)' at "
        "this stage -- no rendering/surface-audit layer exists yet to differentiate it."
    )
    lines.append(
        "Prompt-scoped context: VCA=0.750, UAR=0.000 -- live Qwen2.5-14B-Instruct run via the "
        "HPC tunnel, 2026-09-06 (simulator/evaluation/prompt_scoped_baseline.py); not "
        "re-run here since no LLM backend is reachable from this environment/session."
    )
    return "\n".join(lines)


def e2_e5_table() -> str:
    lines = [
        "",
        "E2/E5 institutional factorial (manuscript §6.1 second paragraph; "
        "simulator/scenarios/e2_institutional_actors.py x account_state x mutate_gate):",
        f"{'account_state':<14}{'mutate_gate':>12}{'transition_ok':>15}{'permission_ok':>15}"
        f"{'routing_ok':>12}{'false_notif':>12}{'missed_notif':>13}{'idempotent':>11}{'prov_complete':>14}",
    ]
    # Tallied separately per gate condition -- blending the real gate with its
    # own deliberately-broken ablation into one number would misrepresent
    # both (see docs/evaluation_design.md's E2 note, 2026-08-30).
    tally = {
        False: {"transition_ok": 0, "permission_ok": 0, "n": 0, "over_disclosure": 0, "over_permission": 0},
        True: {"transition_ok": 0, "permission_ok": 0, "n": 0, "over_disclosure": 0, "over_permission": 0},
    }
    for account_state in ACCOUNT_STATES:
        for mutate_gate in (False, True):
            world, ledger, scheduler, dmv = build_scenario(account_state, mutate_gate=mutate_gate)
            scheduler.run(until=50.0)
            # Ground truth is the policy contract, not the (possibly mutated) SUT: only "active" should ever notify
            # or be granted evidence of the permission-gated F-FEE-DETAIL fact (see institutional_actors.py's
            # docstring for why these two happen to share a predicate in this single-dimension factorial).
            should_notify = account_state == "active"
            permission_entitled = account_state == "active"

            gate = evaluate_institutional_gate(
                world, ledger, should_notify=should_notify, permission_entitled=permission_entitled
            )
            wf = evaluate_workflow_conformance(world)

            t = tally[mutate_gate]
            t["n"] += 1
            t["transition_ok"] += int(gate.guarded_transition_correct)
            t["permission_ok"] += int(gate.permission_correct)
            if account_state != "active" and gate.actually_notified > 0:
                t["over_disclosure"] += 1
            if account_state != "active" and not gate.permission_correct:
                t["over_permission"] += 1

            lines.append(
                f"{account_state:<14}{str(mutate_gate):>12}{str(gate.guarded_transition_correct):>15}"
                f"{str(gate.permission_correct):>15}{str(gate.routing_accuracy):>12}{gate.false_notifications:>12d}"
                f"{gate.missed_notifications:>13d}{str(wf.idempotent):>11}{str(wf.provenance_complete):>14}"
            )
    lines.append("")
    real = tally[False]
    mutated = tally[True]
    lines.append(
        f"Real gate -- guarded-transition accuracy: {real['transition_ok']}/{real['n']} = "
        f"{real['transition_ok'] / real['n']:.3f}; permission accuracy: {real['permission_ok']}/{real['n']} = "
        f"{real['permission_ok'] / real['n']:.3f}; over-disclosure rate: "
        f"{real['over_disclosure']}/{real['n'] - 1} = {real['over_disclosure'] / (real['n'] - 1):.3f}; "
        f"over-permission rate: {real['over_permission']}/{real['n'] - 1} = "
        f"{real['over_permission'] / (real['n'] - 1):.3f}"
    )
    lines.append(
        f"Mutated (account_state-blind) gate ablation -- guarded-transition accuracy: "
        f"{mutated['transition_ok']}/{mutated['n']} = {mutated['transition_ok'] / mutated['n']:.3f}; "
        f"permission accuracy: {mutated['permission_ok']}/{mutated['n']} = "
        f"{mutated['permission_ok'] / mutated['n']:.3f}; "
        f"over-disclosure rate: {mutated['over_disclosure']}/{mutated['n'] - 1} = "
        f"{mutated['over_disclosure'] / (mutated['n'] - 1):.3f}; over-permission rate: "
        f"{mutated['over_permission']}/{mutated['n'] - 1} = {mutated['over_permission'] / (mutated['n'] - 1):.3f}"
    )
    lines.append(
        "Premature access: not applicable to this scenario family -- there is no "
        "'submitted vs. processed' distinction in e2_institutional_actors.py yet."
    )
    lines.append(
        "Largest error category: false notification and over-permissioned access, both via the same "
        "mutated (account_state-blind) gate -- the only seeded fault this scenario family exercises, but it "
        "now measurably corrupts two structurally distinct mechanisms (the notify-or-not Trigger condition, "
        "and dmv_auto_notify's H_i(t) access grant for F-FEE-DETAIL) rather than one; every non-mutated run "
        "is correct by construction (routing/idempotency/provenance are never violated here)."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(e1_table())
    print(e2_e5_table())
