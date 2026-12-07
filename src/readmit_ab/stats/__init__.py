"""Statistics library of the readmission A/B test: pure numpy/scipy, no I/O.

Everything the experiment needs to be planned, monitored and analysed lives here so that the
live analyzer, the offline studies and the unit tests all use exactly the same estimators:

* ``power``      - sample size, power and minimum detectable effect for two proportions;
* ``tests``      - two-proportion z-test, sample-ratio-mismatch check, Welch's t-test;
* ``sequential`` - alpha-spending group-sequential boundaries, the pre-registered decision taken at
  the planned looks (shared by the offline analysis and the live analyzer), and the always-valid
  mixture SPRT;
* ``triggered``  - counterfactual (trigger) analysis on discordant patients;
* ``cuped``      - variance reduction with a pre-treatment covariate;
* ``cluster``    - cluster-robust inference when the same patient appears several times;
* ``guardrails`` - latency and capacity guardrail rules shared by the live and offline decisions;
* ``bandit``     - Thompson sampling allocation and inverse-propensity estimators;
* ``twin``       - vectorised offline twin of the live simulator for Monte-Carlo studies.
"""

from readmit_ab.stats.bandit import ipw_rates, prob_b_better, prob_b_better_exact, thompson_share
from readmit_ab.stats.cluster import as_b_mask, cluster_robust_diff
from readmit_ab.stats.cuped import cuped_adjust
from readmit_ab.stats.guardrails import (
    CAPACITY_TOLERANCE,
    LATENCY_GUARDRAIL_P95_MS,
    LatencyGuardrail,
    capacity_parity_ok,
    latency_guardrail,
)
from readmit_ab.stats.power import (
    expected_rates,
    mde_two_proportions,
    n_per_arm_two_proportions,
    power_two_proportions,
)
from readmit_ab.stats.sequential import (
    always_valid_ci,
    always_valid_p,
    group_sequential_boundaries,
    group_sequential_decision,
    look_days,
    msprt_log_lr,
    obf_spending,
    pocock_spending,
)
from readmit_ab.stats.tests import (
    SRMResult,
    ZTestResult,
    normal_approx_ok,
    srm_test,
    two_proportion_ztest,
    welch_ttest,
    z_from_counts,
)
from readmit_ab.stats.triggered import TriggeredResult, triggered_effect
from readmit_ab.stats.twin import Twin

__all__ = [
    "CAPACITY_TOLERANCE",
    "LATENCY_GUARDRAIL_P95_MS",
    "LatencyGuardrail",
    "SRMResult",
    "TriggeredResult",
    "Twin",
    "ZTestResult",
    "always_valid_ci",
    "always_valid_p",
    "as_b_mask",
    "capacity_parity_ok",
    "cluster_robust_diff",
    "cuped_adjust",
    "expected_rates",
    "group_sequential_boundaries",
    "group_sequential_decision",
    "ipw_rates",
    "latency_guardrail",
    "look_days",
    "mde_two_proportions",
    "msprt_log_lr",
    "n_per_arm_two_proportions",
    "normal_approx_ok",
    "obf_spending",
    "pocock_spending",
    "power_two_proportions",
    "prob_b_better",
    "prob_b_better_exact",
    "srm_test",
    "thompson_share",
    "triggered_effect",
    "two_proportion_ztest",
    "welch_ttest",
    "z_from_counts",
]
