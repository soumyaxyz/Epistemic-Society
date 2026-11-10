"""RETIRED for δ (2026-11-09): realism is no longer an equivalence test. The
sealed protocol reports auditor AUROC, Δ, ROC and TPR at low FPR with
intervals, beside a real-vs-real drift reference, with no margin
(simulator/evaluation/soft_report.py, sealed_e2e.py). The δ = 0.13
derivation below is kept as the record of where that number came from; no
protocol code imports it. ε and u_min (epistemic axis) are unaffected.

Locks the four Experimental Setup placeholders manuscript §5 still
carries as `[number]`/`[δ]`/`[ϵ]`/`[u_min]` (PLAN.md's "the locked run-
count/δ/ε/u_min in Experimental Setup" -- one of the two placeholders
flagged as a pure decision, not an experiment, closeable independent of
E1-E8's own progress). Dispatched 2026-09-07 (item 4 of the user's 4-item
plan via Laptop-ES): "cheap... unblocks honest verdict language regardless
of how [items] 1-3 land," since right now "far above any plausible
equivalence margin" is an assessment, not a computed threshold, so no
pass/fail verdict in the paper is formally well-defined.

Two of the four (δ, ε) have a standard, precise statistical derivation and
are computed here exactly. The other two (u_min, run-count N) don't reduce
to a single formula without an extra assumed parameter this document has
no principled way to supply on its own (an assumed "how bad is a failing
system" effect size, an assumed per-run assertion budget) -- for those,
this module computes what the FIRST TWO require as a function of N and
lets a human read off a defensible N from that table, rather than
manufacturing false precision. This mirrors this repo's own convention for
interpretive calls (see `simulator/evaluation/institutional_actors.py`'s
"permission accuracy" docstring): make the judgment call, document it
inline, don't hide it.

## δ -- source-oracle equivalence margin

The primary reported statistic is Δ = 2*(AUROC - 0.5) (`source_oracle.py`).
Under the null hypothesis that the auditor's true AUROC is exactly 0.5
(the equivalence claim), the Mann-Whitney/Wilcoxon rank-sum statistic's
standard error has the closed form

    SE0(AUROC) = sqrt((n_real + n_synthetic + 1) / (12 * n_real * n_synthetic))

(the same statistic `source_oracle.py`'s classifier-two-sample AUROC
estimates, in its null-variance form -- this is the standard result behind
the normal approximation to the Wilcoxon rank-sum test, not something
specific to this codebase). For a TOST (two one-sided tests) equivalence
test at significance `alpha` with power `1-beta`, the SMALLEST margin the
design has power to confirm, given fixed sample sizes, is

    margin_AUROC = SE0 * (z_{1-alpha} + z_{1-beta})

(Julious 2004's standard TOST margin/power relation applied to Wilcoxon's
SE0 in place of an ordinary two-sample-mean SE -- the substitution is
exact here because the null distribution of the rank-sum statistic is
itself asymptotically normal with this variance). `margin_delta =
2 * margin_AUROC` converts to the paper's own Δ units. Setting δ smaller
than this margin at a given sample size means the study could not
distinguish "truly equivalent" from "merely underpowered" even in
principle -- so δ is locked at (or above) whatever this margin comes out
to for the sample sizes actually used.

## ε -- unsupported-assertion ceiling

At the structured-proposal stage, `Auth_Λ` is a hard, deterministic gate
(`simulator/epistemics/validator.py`'s `validate_or_reject` raises rather
than silently emitting a leaky event) -- UAR=0 there is an architectural
guarantee, proven by the gate's own construction (`tests/test_auth_lambda.py`,
`tests/test_e1_baselines.py`), not a statistical estimate with a
confidence interval. ε as a MEASURED ceiling only becomes meaningful at
the rendered/natural-language surface, where `docs/architecture.md`'s
"Certified vs. natural rendering" gap means residual surface violations
are possible even when the structured stage is clean. Given `n` audited
natural-language assertions with zero observed violations, the one-sided
Clopper-Pearson upper confidence bound at confidence `c` is the exact
(not asymptotic) worst-case rate consistent with that observation:

    epsilon(n, c) = 1 - (1 - c) ** (1 / n)

## u_min and run-count N -- judgment calls, not single formulas

u_min exists specifically to rule out the "always-silent" degenerate
strategy (`baselines.py`'s own control: VCA=0.000, UAR=0.000) from passing
by trivial silence. There is no sample-size-free way to pick "how far
above 0 is far enough" -- that is a substantive claim about what counts as
a useful system, not a statistical estimate. This module does not invent
one; `recommend_locked_parameters` below states the chosen value and why,
the same way `institutional_actors.py` documents its "permission accuracy"
interpretation. Run-count N is deliberately reused from E8's own already-
specified scale grid (`N ∈ {10, 35, 75, 155}`,
docs/evaluation_design.md/manuscript §6) rather than invented separately,
so this document adds one fewer free parameter to the paper, not one more.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import norm

E8_SCALE_GRID = (10, 35, 75, 155)


def auc_null_se(n_real: int, n_synthetic: int) -> float:
    """Standard error of the Wilcoxon-rank-sum-based AUROC estimator under
    the null hypothesis AUROC=0.5 (Mann-Whitney U normal approximation)."""
    return ((n_real + n_synthetic + 1) / (12.0 * n_real * n_synthetic)) ** 0.5


def min_detectable_auroc_margin(n_real: int, n_synthetic: int, *, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest TOST equivalence margin (AUROC units) this design has
    `power` to confirm at significance `alpha`, given fixed sample sizes."""
    z_alpha = norm.ppf(1 - alpha)
    z_beta = norm.ppf(power)
    return auc_null_se(n_real, n_synthetic) * (z_alpha + z_beta)


def min_detectable_delta_margin(n_real: int, n_synthetic: int, *, alpha: float = 0.05, power: float = 0.80) -> float:
    """Same as min_detectable_auroc_margin, in Δ=2*(AUROC-0.5) units --
    the statistic source_oracle.py actually reports."""
    return 2.0 * min_detectable_auroc_margin(n_real, n_synthetic, alpha=alpha, power=power)


def required_n_for_delta_margin(
    target_delta_margin: float, *, ratio: float = 1.0, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Smallest n_synthetic (with n_real = ratio * n_synthetic) whose
    min_detectable_delta_margin is <= target_delta_margin. Closed form,
    inverting the margin formula directly rather than searching."""
    z_alpha = norm.ppf(1 - alpha)
    z_beta = norm.ppf(power)
    z_sum = z_alpha + z_beta
    # margin_delta = 2*sqrt((n_r+n_s+1)/(12*n_r*n_s)) * z_sum, n_r = ratio*n_s
    # => (n_r+n_s+1) = (target/(2*z_sum))**2 * 12*n_r*n_s
    # let n_s = n; n_r = ratio*n => n*(ratio+1)+1 = k * ratio * n**2, k = 12*(target/(2*z_sum))**2
    k = 12.0 * (target_delta_margin / (2.0 * z_sum)) ** 2
    # k*ratio*n^2 - (ratio+1)*n - 1 = 0 -- quadratic in n
    a, b, c = k * ratio, -(ratio + 1), -1.0
    n = (-b + (b**2 - 4 * a * c) ** 0.5) / (2 * a)
    import math

    return max(2, math.ceil(n))


def clopper_pearson_upper_bound(n: int, *, k: int = 0, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper confidence bound on a binomial rate
    given `k` observed successes (violations) in `n` trials. Exact, not
    asymptotic -- for k=0 this reduces to the well-known
    1 - (1-confidence)**(1/n) "rule of three"-family bound."""
    if k == 0:
        return 1.0 - (1.0 - confidence) ** (1.0 / n)
    from scipy.stats import beta

    return float(beta.ppf(confidence, k + 1, n - k))


@dataclass(frozen=True)
class LockedParameters:
    run_count_n: int
    delta_margin: float  # Δ units
    epsilon: float
    u_min: float
    rationale: str


def recommend_locked_parameters(
    *,
    n_real_mailbox: int = 60,
    n_synthetic_mailbox: int = 14,
    n_real_group: int = 60,
    n_synthetic_group: int = 6,
    audited_assertions_per_run: int = 10,
    alpha: float = 0.05,
    power: float = 0.80,
    confidence: float = 0.95,
) -> LockedParameters:
    """The actual proposal -- and the headline result of this whole module
    is NOT a tidy number, it is that the CURRENTLY available sample sizes
    cannot support a meaningful δ at all: at n_synthetic=14 (mailbox) /
    6 (group), the minimum-detectable margin is already ~0.5-0.6 in Δ
    units -- larger than nearly the entire possible range of Δ∈[-1,1], so
    "equivalent within δ" would be satisfied by almost any result. That is
    not a usable equivalence claim; it means the design is underpowered,
    not that the generator is close to real.

    So the run-count N this function locks is chosen FOR its effect on δ,
    not independently of it: N=155, the top of E8's own N∈{10,35,75,155}
    scale grid, projected onto the mailbox/group synthetic-packet counts
    at the same synthetic:real ratio the actual 2026-09-07 mailbox run
    used (14:60 ≈ 0.233) -- giving δ≈0.13, the tightest margin reachable
    within the grid's existing values. N=75 (the grid's next-tightest
    point) only reaches δ≈0.18 -- still usable, but looser. N=10 or N=35
    give δ≥0.27-0.51, i.e. not meaningfully different from having no
    margin at all. Recommendation: lock N=155 for whatever run generates
    D_final's mailbox/group packets specifically (not necessarily every
    E1/E2/E5 replication, which has its own, separate cost/power
    tradeoff) -- see equivalence_power_analysis.py's own __main__ for the
    full sensitivity table across all four grid points."""
    projected_ratio = n_synthetic_mailbox / n_real_mailbox  # 14/60, the only real data point available
    n = 155
    n_synth_projected = n
    n_real_projected = round(n / projected_ratio)

    delta_current_mailbox = min_detectable_delta_margin(n_real_mailbox, n_synthetic_mailbox, alpha=alpha, power=power)
    delta_current_group = min_detectable_delta_margin(n_real_group, n_synthetic_group, alpha=alpha, power=power)
    delta_current = max(delta_current_mailbox, delta_current_group)

    delta = min_detectable_delta_margin(n_real_projected, n_synth_projected, alpha=alpha, power=power)

    epsilon = clopper_pearson_upper_bound(n * audited_assertions_per_run, k=0, confidence=confidence)

    u_min = 0.90  # substantive floor: far above the always-silent baseline's
    # VCA=0.000 (baselines.py), comfortably below the full system's observed
    # VCA=1.000 (leaves room for legitimate false-rejection noise without
    # tolerating a system that silently drops most of its useful output).

    rationale = (
        f"HEADLINE FINDING: at currently-available sample sizes (mailbox "
        f"n_real={n_real_mailbox}/n_synth={n_synthetic_mailbox}, group "
        f"n_real={n_real_group}/n_synth={n_synthetic_group}), the smallest "
        f"honestly-lockable δ is {delta_current:.3f} (Δ units) -- too loose to "
        f"be a meaningful equivalence claim (Δ's own range is [-1,1]). "
        f"N={n}: locked as E8's own top scale-grid value specifically "
        f"because it is what makes a usable δ reachable, projecting the "
        f"current mailbox run's synthetic:real ratio ({n_synthetic_mailbox}:"
        f"{n_real_mailbox}) up to n_synth={n_synth_projected}/"
        f"n_real={n_real_projected}. δ={delta:.3f} (Δ units) at that "
        f"projected scale, alpha={alpha}, power={power} -- the equivalence "
        f"claim is only formally testable once D_final's mailbox/group "
        f"packet counts actually reach this scale, not at today's reduced-"
        f"scale numbers. ε={epsilon:.4f}: Clopper-Pearson upper "
        f"{confidence:.0%} bound for zero observed unsupported assertions "
        f"across N*{audited_assertions_per_run}={n * audited_assertions_per_run} "
        f"audited natural-language-rendering-stage assertions (the structured-"
        f"proposal stage's own ε is 0 by proof, not by this bound -- see module "
        f"docstring). u_min=0.90: a substantive judgment call, not derived from "
        f"n -- see recommend_locked_parameters' own docstring."
    )
    return LockedParameters(run_count_n=n, delta_margin=delta, epsilon=epsilon, u_min=u_min, rationale=rationale)


if __name__ == "__main__":
    params = recommend_locked_parameters()
    print(f"N (run-count per condition) = {params.run_count_n}")
    print(f"delta (source-oracle equivalence margin, Delta units) = {params.delta_margin:.4f}")
    print(f"epsilon (unsupported-assertion ceiling, rendered-surface stage) = {params.epsilon:.4f}")
    print(f"u_min (communication-utility floor) = {params.u_min:.4f}")
    print()
    print(params.rationale)
    print()
    print("Sensitivity: min-detectable delta margin (Delta units) at each E8 scale-grid N,")
    print("assuming synthetic:real ratio matches the current mailbox run (14:60 ~= 0.233):")
    ratio = 14 / 60
    for grid_n in E8_SCALE_GRID:
        # grid_n here stands in for n_synthetic at that scale point.
        n_real_equiv = round(grid_n / ratio)
        m = min_detectable_delta_margin(n_real_equiv, grid_n)
        print(f"  n_synthetic={grid_n:4d} (n_real~={n_real_equiv:4d}): delta_min={m:.4f}")
