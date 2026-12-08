// Small report, project P2. Build: python report/build.py (see report/README.md).
// Numbers come from reports/**/results/*.json and data/processed/*.json. Exceptions, stated in the text:
// the 50/57 ms validation cost and the 8 ms sniffio cost (code comments), the score equality check
// (reports/runs/*.db) and the promotion state (MLflow registry).

#let ink = rgb("#1f2933")
#let muted = rgb("#5b6b7b")
#let teal = rgb("#0f8b8d")
#let red = rgb("#c0392b")
#let soft = rgb("#eef2f5")

#set document(
  title: "The model won and we still said no: a pre-registered A/B test of a readmission model",
  author: ("Abed El Rahmane Jaafir", "Ghandi Mahmoud", "Ghadi El Basha"),
)
#set page(
  paper: "a4",
  margin: (x: 2.1cm, top: 2.0cm, bottom: 2.0cm),
  numbering: "1",
  footer: context [
    #set text(size: 8pt, fill: muted)
    MLOps, USJ / ESIB · Group 3 · Project P2
    #h(1fr)
    #counter(page).display("1 / 1", both: true)
  ],
)
#set text(font: "Libertinus Serif", size: 10pt, fill: ink, lang: "en")
#set par(justify: true, leading: 0.56em, spacing: 0.72em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.05em, below: 0.55em)[
  #set text(size: 12pt, weight: "bold")
  #if it.numbering != none [#counter(heading).display() #h(0.4em)]
  #it.body
]
#show heading.where(level: 2): it => block(above: 0.85em, below: 0.45em)[
  #set text(size: 10pt, weight: "bold", style: "italic")
  #if it.numbering != none [#counter(heading).display() #h(0.4em)]
  #it.body
]
#show raw: set text(font: "DejaVu Sans Mono", size: 8pt)
#show figure.caption: it => {
  set text(size: 8.6pt)
  set par(justify: true, leading: 0.5em)
  align(left, block(width: 100%)[*#it.supplement #context it.counter.display(it.numbering).* #it.body])
}
#set figure(gap: 0.55em)
#show figure: set block(above: 0.95em, below: 0.95em)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 5pt, y: 3.2pt))
#show table: set text(size: 8.8pt)
#let rule = table.hline(stroke: 0.5pt + ink)
#let thin = table.hline(stroke: 0.3pt + muted)

// ---------------------------------------------------------------- title block
#align(center)[
  #text(size: 8.8pt, fill: muted, tracking: 0.4pt)[MACHINE LEARNING OPERATIONS (MLOPS) · USJ / ESIB · PROJECT P2 · GROUP 3]
  #v(0.25em)
  #text(size: 17pt, weight: "bold")[The model won and we still said no]
  #v(-0.35em)
  #text(size: 12pt)[A pre-registered A/B test of a 30-day readmission model, a failed guardrail, and its confirmatory replication]
  #v(0.2em)
  #text(size: 10pt)[Abed El Rahmane Jaafir · Ghandi Mahmoud · Ghadi El Basha]
  #v(-0.35em)
  #text(size: 9pt, fill: muted)[Instructor: Dr Antoine Samaha · December 2026 · #link("https://github.com/abed-r-j/readmission-ab-test")[`github.com/abed-r-j/readmission-ab-test`]]
]
#v(0.2em)
#block(fill: soft, inset: (x: 10pt, y: 8pt), radius: 2pt, width: 100%)[
  #set text(size: 9.2pt)
  *Abstract.* A call centre phones the 15% of discharged diabetic patients with the highest predicted
  risk of readmission. We test whether ranking them with a gradient-boosting challenger (B) instead of
  the logistic-regression champion (A) lowers 30-day readmissions. The design was frozen before any
  traffic: 180,000 patients per arm, four O'Brien-Fleming looks, four guardrails. Experiment 1 found
  B − A = −0.343 pt (95% CI −0.520 to −0.167) and exceeded the batch-replay latency budget by 37 ms,
  so the pre-registered rule kept A. The cause was 50 ms of input validation per call in the serving
  pipeline, not the model. After an exact, self-checked fast scoring path, an independent
  pre-registered replication gave −0.324 pt (−0.501 to −0.147) with every guardrail passing, and B
  was promoted by one alias move. Outcomes are simulated; the platform and the statistics are not.
]

// ---------------------------------------------------------------- 1
= Problem and decision

The unit of decision is a discharge. Each model scores the patient and flags them for a follow-up
call when the score reaches the model's own 85th validation percentile (A: 0.1133, B: 0.1257), so
both arms call the same share of patients (14.6% and 14.5% in the confirmatory run) and the
experiment measures ranking quality, not call volume. Data are the UCI Diabetes 130-US hospitals records [1], reduced to the first encounter per
patient with deaths and hospice discharges removed: 69,987 patients, split by patient 70/15/15 with
seed 42 (test: 10,499 patients, base rate 8.63%).

A is a logistic regression on six features (age, gender, time in hospital, number of lab procedures,
medications and diagnoses); B is a histogram gradient boosting on all features. On the test split B
ranks better: AUC 0.653 (95% bootstrap CI 0.634 to 0.672) against 0.584 (0.565 to 0.603), and recall
at 15% capacity 0.321 against 0.206 (difference 0.115, CI 0.077 to 0.151). The registration gate
required the validation recall gap (0.113) to exceed twice its bootstrap standard error
(2 × 0.018 = 0.036).

*Decision.* Experiment 1: keep A (benefit significant, latency guardrail failed). Experiment 2,
after a serving fix that leaves model version 2 untouched: ship B. The observed benefit is 32
readmissions prevented per 10,000 discharges (95% CI 15 to 50), a 4.0% relative reduction, valued at
491,907 USD per 10,000 discharges (222,797 to 761,017) under the stated assumptions of 15,200 USD per
readmission, 25 USD per call and identical call volume in both arms.

// ---------------------------------------------------------------- 2
= Platform and the design decisions worth defending

#let node(x, y, w, h, title, sub, fill: white) = place(
  dx: x * 1cm, dy: y * 1cm,
  rect(width: w * 1cm, height: h * 1cm, radius: 2pt, stroke: 0.6pt + ink, fill: fill, inset: 2.5pt,
    align(center + horizon, par(justify: false, leading: 0.38em)[
      #show raw: set text(size: 6.2pt)
      #text(size: 7.6pt, weight: "bold")[#title] \ #text(size: 6.5pt, fill: muted)[#sub]
    ])),
)
#let arrow(x1, y1, x2, y2, dash: none) = {
  place(line(start: (x1 * 1cm, y1 * 1cm), end: (x2 * 1cm, y2 * 1cm),
    stroke: (paint: ink, thickness: 0.6pt, dash: dash)))
  let a = calc.atan2(x2 - x1, y2 - y1)
  let s = 0.17
  let p(ang) = ((x2 - s * calc.cos(ang)) * 1cm, (y2 - s * calc.sin(ang)) * 1cm)
  place(polygon(fill: ink, (x2 * 1cm, y2 * 1cm), p(a + 24deg), p(a - 24deg)))
}
#let lbl(x, y, body) = place(dx: x * 1cm, dy: y * 1cm, {
  show raw: set text(size: 6.2pt)
  text(size: 6.5pt, fill: muted, body)
})

#figure(
  kind: image,
  block(width: 16.6cm, height: 6.15cm, {
    node(0, 1.75, 2.7, 1.2, [simulator], [virtual patients `nbr:clone` \ delayed outcomes], fill: soft)
    node(3.6, 1.75, 3.1, 1.2, [router], [sticky sha256 assignment \ no fallback to A])
    node(8.2, 0.35, 3.0, 1.1, [variant-a], [alias `champion` \ fast path + self-check])
    node(8.2, 3.3, 3.0, 1.1, [variant-b], [alias `challenger` \ fast path + self-check])
    node(12.7, 1.8, 3.0, 1.1, [MLflow registry], [v1 = A, v2 = B \ threshold as version tag])
    node(12.7, 0.0, 3.0, 0.9, [promote / rollback], [reads `decision.json`], fill: soft)
    node(3.6, 5.05, 3.1, 1.0, [exposure log], [SQLite, first exposure wins \ shadow score, propensity])
    node(7.7, 5.05, 3.1, 1.0, [analyzer], [same `stats` code as offline \ looks + guardrails])
    node(11.6, 5.05, 2.3, 1.0, [Prometheus], [7 alert rules])
    node(14.6, 5.05, 2.0, 1.0, [Grafana], [A vs B board])
    arrow(2.7, 2.35, 3.6, 2.35)
    arrow(6.7, 2.1, 8.2, 1.1)
    arrow(6.7, 2.6, 8.2, 3.65)
    arrow(12.7, 2.1, 11.2, 1.1, dash: "dashed")
    arrow(12.7, 2.6, 11.2, 3.65, dash: "dashed")
    arrow(14.2, 0.9, 14.2, 1.8)
    arrow(5.15, 2.95, 5.15, 5.05)
    arrow(6.7, 5.55, 7.7, 5.55)
    arrow(10.8, 5.55, 11.6, 5.55)
    arrow(13.9, 5.55, 14.6, 5.55)
    arrow(10.6, 4.4, 12.2, 5.05)
    lbl(0.2, 3.05, [`/predict`, `/outcome`])
    lbl(6.6, 1.15, [assigned])
    lbl(6.3, 3.4, [and shadow])
    lbl(11.35, 2.22, [poll alias,])
    lbl(11.35, 2.5, [hot swap])
    lbl(14.35, 1.2, [alias move])
    lbl(5.3, 3.9, [one writer])
    lbl(11.55, 4.35, [`/metrics`, label `variant`])
  }),
  caption: [Architecture. One image runs every Python service under Docker Compose on one CPU
    laptop. Each request is scored by both models: the assigned score is acted on, the other is
    logged as a shadow score. Dashed arrows are registry polls, not request traffic.],
) <arch>

Five choices carry the validity of the result.

*Assignment is a pure function.* `sha256(salt:user_id) mod 10,000 < 5,000` selects B. The exposure
log is not needed to route a returning patient; it is used to verify stickiness. Both experiments
recorded 0 patients served by two variants and 0 hash mismatches over 360,000 users each.

*No silent fallback to A.* When an arm fails the router returns the error and the patient stays in
their arm. Serving A to a patient assigned to B would move treated patients into control and bias
the estimate towards zero while the error-rate panel stayed green. The analysis is intention to treat.

*The statistics are computed from the log, not from counters.* Prometheus counters reset on restart
and cannot join an outcome to its exposure. The analyzer recomputes every estimate from SQLite and
exports them as gauges; Prometheus only stores and alerts (sample ratio, sticky violation, capacity
mismatch, stalled outcome feed, latency guardrail, variant errors, target down).

*Shadow scores are logged.* Knowing what the other model would have said identifies the patients on
which the two arms can differ at all. Section 7 shows this is worth a factor 3.4 in sample size.

*Promotion is an alias move with a gate.* Variants follow the registry aliases and hot swap on
change. `python -m readmit_ab.promote` refuses unless `decision.json` says `ship_b` for the
configured experiment, and stores the previous champion version as a tag for `--rollback`.

// ---------------------------------------------------------------- 3
= Constraints found before any traffic was sent

== The experiment needs 38 years of patients

Under the outcome model of the brief (a call avoids the readmission of a flagged patient who would
have been readmitted, with probability $p = 0.30$) the effect is fixed by design:
$"effect" = -p dot "base rate" dot ("recall"_B - "recall"_A)$. With the validation inputs this is
−0.294 pt on a base of 8.2%, a 3.6% relative change. Detecting it with 80% power at two-sided
α = 0.05 takes 133,774 patients per arm, which is 38 years at 7,000 eligible discharges per year (the
rate of the dataset itself: 69,987 patients in ten years, over 130 hospitals). A real hospital could not run this test; the honest options are a larger network, a stronger
intervention, or a simulator. We planned 180,000 per arm (power 0.90 for the expected effect), which
replays each of the 10,499 test patients 34 times on average.

== The replacement trap

The brief allows drawing test patients with replacement and asks for sticky randomisation on
`patient_nbr`. Combined, the two instructions break the test. If the real patient id is hashed, all
copies of a patient land in the same arm, the arms differ by which 10,499 patients they hold, and the
z-test counts 360,000 observations as independent. In 2,000 simulated A/A experiments the naive
false-positive rate is 16% at 10,000 draws, 76% at 360,000 and 85% at 1,000,000 (@trap).
Cluster-robust standard errors [9] restore the nominal level (5.8% at both 360,000 and 1,000,000
draws) but the detectable effect then stops improving at 1.73 pt, six times the effect we are
looking for: no amount of replay can find it.

We therefore randomise *virtual patients* `<patient_nbr>:<clone>`, each with its own assignment and
its own responder draw. The naive test is then valid (A/A false-positive rate 4.0% to 6.0% across
sample sizes) and the detectable effect at 360,000 is 0.29 pt. The price is stated in section 8:
the power is bought for the simulated population only. A cluster-robust estimate on the real patient
is still reported with every result as a sensitivity check.

#figure(
  image("/reports/figures/replacement_trap.png", width: 13.4cm),
  caption: [Hashing the real patient id while replaying patients turns a 5% test into an 85% one at
    1,000,000 draws (left). The cluster-robust correction is valid but cannot detect less than
    1.73 pt (right); randomising clones keeps both validity and sensitivity.],
) <trap>

== Peeking

A dashboard that refreshes every 5 seconds invites early stopping. Over 20,000 simulated A/A
experiments of the planned size, stopping at the first daily p < 0.05 rejects in 27.5% of runs, and
weekly naive looks in 12.3% (@peek). Four O'Brien-Fleming looks with Lan-DeMets spending [2, 3] hold
4.6% and keep 90.5% power against 91.1% for the fixed horizon, with an expected stop at day 21.3. A
Pocock boundary costs five points of power (85.9%). The always-valid p-value of the mixture SPRT
[4], read daily, is conservative (1.3%) and pays for it with 69% power. We therefore decide on the
O'Brien-Fleming looks and display the always-valid interval as the only number that may be read
between looks.

#figure(
  image("/reports/figures/peeking_fpr.png", width: 12.2cm),
  caption: [False-positive rate of an A/A test against the number of looks. Naive daily stopping
    reaches 27.5%; the three sequential designs shown stay under 5%.],
) <peek>

== Pre-registration

The design was committed and tagged `prereg-v1` before the first request, from validation data only;
the analysis code reads its constants from the same settings object as the services (@prereg).

#figure(
  table(
    columns: (3.4cm, 1fr),
    align: (left, left),
    rule,
    [Primary metric], [30-day readmission rate; effect = rate#sub[B] − rate#sub[A]\; unpooled two-proportion z-test, two-sided α = 0.05],
    [Sample and duration], [Minimum detectable effect 0.30 pt at power 0.90: 172,338 per arm. Planned: 180,000 virtual patients per arm over 28 simulated days, 50/50, intention to treat],
    [Looks], [Days 7, 14, 21, 28; O'Brien-Fleming boundaries |z| ≥ 4.33, 2.96, 2.36, 2.01],
    [Guardrails], [Sample ratio (χ² p < 0.001 invalidates the run) · latency (p95 of B ≤ 100 ms on single requests; on batch replay p95#sub[B] − p95#sub[A] ≤ 100 ms) · capacity parity (flag rates within 1.5 pt) · zero sticky violations],
    [Decision rules], [(1) sample ratio mismatch: discard and restart with a new salt; (2) boundary crossed for B and all guardrails hold: promote B; (3) boundary crossed for B, a guardrail fails: keep A, fix B, re-test; (4) no crossing by day 28: keep A; (5) boundary crossed for A: keep A],
    [Secondary, not decisive], [Triggered, CUPED and always-valid estimates; effect by age band, gender and admission type],
    rule,
  ),
  caption: [The pre-registered design (tag `prereg-v1`). Rule 3 is the one experiment 1 triggered.],
) <prereg>

// ---------------------------------------------------------------- 4
= Experiment 1: the model wins, the guardrail says no

Experiment `readmit-ab-2026-12` (salt v1, simulator seed 42) exposed 179,907 patients to A and
180,093 to B (sample ratio p = 0.757) with complete outcomes. Readmission rates were 8.12% (14,606)
and 7.78% (14,003): B − A = −0.343 pt (95% CI −0.520 to −0.167), z = −3.81, p = 0.00014. The
statistic at the four looks was −2.25, −1.72, −2.49 and −3.81; the boundary was crossed at look 3
(@cum). Flag rates were 14.67% and 14.45%, inside the parity tolerance, and no patient changed arm.

#figure(
  image("/reports/exp1/figures/ab_cumulative_effect.png", width: 12.6cm),
  caption: [Experiment 1, cumulative effect. The estimate crosses the O'Brien-Fleming boundary at the
    third look (red squares) and ends at −0.34 pt, next to the simulator's ground truth of
    −0.30 pt. At day 7 a naive reader would already have seen |z| = 2.25.],
) <cum>

The latency guardrail failed. On the batch replay recorded in the exposure log, p95 was 190.3 ms for
A and 327.5 ms for B: a difference of 137.2 ms (bootstrap 95% CI 117.5 to 153.5) against a budget of
100 ms. The guardrail as written also names a single-request measurement, and that one was inside
the budget (p95 of 70.2 ms for B alone, 74.0 ms through the router, @lat). The text did not say
which measurement decides; we applied the stricter reading and rule 3: *keep A, fix B, re-test.*
The benefit left on the table by that decision was 34 readmissions per 10,000 discharges (CI 17
to 52). We consider
this the main result of the project: the guardrail was written before the data, so a statistically
significant and clinically favourable effect did not override it.

== The dashboard and the report disagreed

While the offline analysis returned "keep A", the Grafana verdict tile showed "Ship B" (@dash1). The
live analyzer had its own decision logic: it decided on the always-valid p-value (0.0009 < α) and
on the final z-test, and never evaluated the guardrails. Two implementations of one rule had drifted apart, and the wrong
one was the one an operator looks at. The fix removes the second implementation: the analyzer now
calls the same guardrail function and the same pre-registered look schedule as the offline study
(shared module `readmit_ab/stats`). Replayed on the log of experiment 1 it returns "Keep A -
guardrail", identical to the report.

#figure(
  box(clip: true, width: 16.6cm, height: 2.2cm, stroke: 0.4pt + muted,
    place(top + left, image("/docs/img/grafana_exp1_dashboard.png", width: 16.6cm, height: 13.747cm))),
  caption: [Evidence of the defect, not a result: the verdict row of the experiment 1 dashboard as
    rendered by the *old* analyzer. It says "Ship B" while B was failing the latency guardrail.],
) <dash1>

// ---------------------------------------------------------------- 5
= Root cause and an exact fast path

The latency was not in the model. Profiling the variant service showed that the scikit-learn
pipeline of B spends about 50 ms per call on per-column input validation of the DataFrame, in the
encoder and again in the classifier, whatever the batch size: about 50 ms for one patient and 57 ms
for 512. The fitted trees need well under a millisecond. Two earlier throughput defects had already
been removed: concurrent requests are now coalesced into one model call (micro-batching), and a
missing optional dependency (`sniffio`) had made the HTTP client rescan `sys.path` on every request,
about 8 ms each.

The fix is confined to serving. `serving/fastpath.py` reads the fitted preprocessing (encoder
categories, scaler statistics, column order), builds the classifier's input matrix itself with
dictionary lookups, and calls the fitted classifier directly. Nothing is retrained or re-registered.
Because a wrong score would silently change who gets called, the fast path has to earn its place at
every model load: it is compared with the registered pipeline on a probe set covering every known
category, unseen categories, missing values and ±∞, and it is used only if all scores agree within
$10^(-12)$ and all flags are identical. Otherwise the service falls back to the pipeline. The exposure
logs give the check at full scale: for each of the 10,499 test patients and for both models, the
scores logged in experiment 2 (fast path) equal those logged in experiment 1 (pipeline), with a
maximum absolute difference of 0.

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    rule,
    table.header(
      [], table.cell(colspan: 2, align: center)[p50 (ms)], table.cell(colspan: 2, align: center)[p95 (ms)], table.cell(colspan: 2, align: center)[requests / s],
      [Endpoint, concurrency 1], [before], [after], [before], [after], [before], [after],
    ),
    thin,
    [variant A (champion)], [14.1], [2.6], [19.5], [3.8], [59], [334],
    [variant B (challenger)], [51.2], [4.8], [70.2], [9.4], [18], [161],
    [router (scores both models)], [56.6], [9.5], [74.0], [15.4], [17], [92],
    rule,
  ),
  caption: [Single-request latency before and after the fast path (600 requests per cell, 0 errors).
    B alone is 7.5 times faster at p95; through the router p95 falls from 74.0 to 15.4 ms.],
) <lat>

// ---------------------------------------------------------------- 6
= Confirmatory experiment and promotion

Scores did not change, so replaying the same patients with the same salt would have reproduced
experiment 1 by construction. Amendment 1 (tag `prereg-v2`, committed before the confirmatory
traffic) therefore specifies an independent replication: new experiment id `readmit-ab-2026-12b`,
new salt, simulator seed 43, new responder seed. Sample size, looks, α, metrics and decision rules
are unchanged. The amendment also closes an ambiguity of the original text, which gave two latency
measurements without saying which decides: both must pass.

#figure(
  placement: auto,
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    rule,
    table.header([], [Experiment 1], [Experiment 2 (confirmatory)]),
    thin,
    [Patients, A / B], [179,907 / 180,093], [180,216 / 179,784],
    [Sample ratio test, p], [0.757], [0.472],
    [Readmission rate, A / B], [8.12% / 7.78%], [8.14% / 7.82%],
    [*Effect B − A (95% CI)*], [*−0.343 pt (−0.520 to −0.167)*], [*−0.324 pt (−0.501 to −0.147)*],
    [z; fixed-horizon p; always-valid p], [−3.81; 0.00014; 0.0009], [−3.58; 0.00034; 0.0051],
    [z at looks 1 to 4 (boundary 4.33, 2.96, 2.36, 2.01)], [−2.25, −1.72, *−2.49*, −3.81], [−0.26, −2.46, *−3.05*, −3.58],
    [Flag rate, A / B (tolerance 1.5 pt)], [14.67% / 14.45%], [14.59% / 14.52%],
    [Sticky violations; request errors], [0; 0], [0; 0],
    [Batch p95 latency, A / B (ms)], [190.3 / 327.5], [144.3 / 166.6],
    [Batch p95 difference (budget 100 ms)], [#text(fill: red)[*137.2: fail*]], [22.3: pass],
    [Single-request p95 through the router (budget 100 ms)], [74.0], [15.4: pass],
    thin,
    [Cluster-robust CI (real patient)], [−0.549 to −0.138], [−0.526 to −0.122],
    [Triggered estimate (95% CI)], [−0.311 (−0.406 to −0.215)], [−0.341 (−0.438 to −0.244)],
    [Simulator ground truth], [−0.297 pt], [−0.297 pt],
    thin,
    [*Pre-registered decision*], [*Keep A (rule 3)*], [*Ship B (rule 2)*],
    rule,
  ),
  caption: [The two experiments side by side. The effect replicates within 0.02 pt; the only line
    that changes the decision is the latency guardrail. Bold z values mark the look at which the
    boundary was crossed.],
) <both>

Experiment 2 gave B − A = −0.324 pt (95% CI −0.501 to −0.147), z = −3.58, p = 0.00034, again
crossing at look 3 (@both). Its first look is instructive next to experiment 1: z = −0.26 at day 7
here, −2.25 there, for the same true effect. A decision taken at day 7 would have depended on the
seed. All four guardrails held (@dash2), the alert panel of the dashboard read "No alert firing" (fourth row, outside the crop), and rule 2 applied.
Every estimator covers the simulator's ground truth of −0.297 pt (@forest).

#figure(
  placement: auto,
  box(clip: true, width: 16.6cm, height: 10.02cm, stroke: 0.4pt + muted,
    place(top + left, image("/docs/img/grafana_exp2_dashboard.png", width: 16.6cm, height: 16.254cm))),
  caption: [Experiment 2 on the provisioned dashboard, with the corrected analyzer (top three rows
    of five). The verdict, the −0.32 pt effect, the sample-ratio p-value of 0.47, zero sticky
    violations, the z statistic crossing the stopping boundary and the four pre-registered looks agree
    with the offline analysis.],
) <dash2>

*Promotion.* The promote command read the `ship_b` decision, moved the `champion` alias from
version 1 to version 2 and recorded version 1 for rollback. The champion service picked up the new
alias at its next poll (every 30 s) and served version 2 without a restart or a rebuild. The
registry now carries the tags `previous_champion_version` (1) and `promoted_by_experiment`
(the confirmatory experiment id), and the champion service reports model version 2 in its
metrics. The screenshot in @dash2 was taken before this step.

// ---------------------------------------------------------------- 7
= What else the data says

#figure(
  placement: auto,
  image("/reports/exp2/figures/ab_estimators_forest.png", width: 12.4cm),
  caption: [Experiment 2, five estimators of the same effect. Restricting the analysis to
    discordant patients halves the interval (±0.097 against ±0.177 pt); CUPED on the champion
    score gains nothing.],
) <forest>

*Triggered analysis is the efficient estimator here.* The two models flag the same patients four
times out of five; only the 20.0% of patients flagged by exactly one model can have a different
outcome in the two arms. Among them the effect is −1.71 pt (13.39% against 11.68%), which diluted
back to all patients gives −0.341 pt (−0.438 to −0.244). The half-width falls from 0.177 to
0.097 pt, a variance ratio of 3.36 (3.43 in experiment 1): the same precision with 3.4 times fewer
patients [6]. It was pre-registered as secondary and it requires the shadow score, which is why the
router logs it. CUPED [5] with the champion score as covariate is a negative result worth
reporting: the covariate correlates only 0.06 with the outcome, so the variance ratio is 1.003.

*A bandit is cheaper in patients, and worse for inference.* Over 56 days and 720,000 patients (500
runs, outcomes arriving 2 days late, 5% minimum share), Thompson sampling [7, 8] incurs 226 extra
readmissions relative to always serving B, against 538 for the 28-day test followed by commitment
and 1,071 for a permanent 50/50 split (@bandit). It ended on the wrong arm in 0.0% of runs
(test-then-commit: 0.2%). The cost appears in the estimate: the naive difference of means under
adaptive allocation is biased by −0.014 pt, and the inverse-propensity estimator that removes the
bias has a standard deviation of 0.138 pt on 720,000 patients, against a standard error of 0.090 pt
for the fixed 28-day test on half as many. This is why the
router logs the assignment propensity, and why a regulated decision would still use the fixed test.

#figure(
  placement: top,
  image("/reports/figures/bandit_regret.png", width: 12.2cm),
  caption: [Cumulative regret in readmissions relative to always serving B. Thompson sampling ends
    at 226, test-then-commit at 538, a permanent 50/50 split at 1,071.],
) <bandit>

*The replay cannot be more certain than the patients it replays.* Treating the 10,499 test patients
as a sample from a population, a patient bootstrap puts the true effect at −0.297 pt with a 95%
interval of −0.394 to −0.200, a half-width of 0.097 pt that no amount of simulated traffic reduces.
The A/B interval at the planned size is ±0.177 pt, so the experiment is still the wider of the two;
beyond 600,588 virtual patients per arm it would become more precise than the population it replays
and further traffic would only add false confidence.

*Subgroups are exploratory.* Of 11 subgroup tests in experiment 2, two pass a Bonferroni threshold
(women, −0.46 pt; African American patients, −0.63 pt). No subgroup has a positive point estimate,
and no decision rests on them. One deviation from the pre-registration: it named age band, gender
and admission type, and the analysis reports age band, gender and race.

// ---------------------------------------------------------------- 8
= Limitations and next steps

- *The clinical effect is an assumption.* Outcomes follow a documented potential-outcomes model with
  $p = 0.30$. The router, the log, the sequential test and the guardrails are real; the −0.32 pt
  and the 491,907 USD illustrate the method and are not evidence about follow-up calls.
- *Virtual patients buy power for the simulated population only* (section 7). In production the
  alternatives are a multi-site test or a stronger endpoint.
- *Batch replay latency is a proxy* for per-discharge latency; the single-request benchmark is the
  closer measurement, and both are required to pass since Amendment 1.
- *Shadow scoring is awaited*, so client latency includes the slower model. The router is a single
  Python worker (about 90 to 120 single requests per second; the batch endpoint carries the replay)
  and SQLite has a single writer. The latency budget holds at concurrency 1, the real arrival
  rate; at 16 concurrent single requests the router's p95 is 300 ms after the fix and was 257 ms
  before it. Both are deliberate at this scale and would be replaced by an
  asynchronous shadow call and a server database beyond it.
- *The fast path depends on scikit-learn internals.* The load-time self-check and the fallback bound
  the risk to a slower service, never a wrong score.
- *Discrimination is modest* (AUC 0.58 and 0.65), and fairness was examined only through per-group
  rates and the exploratory subgroup effects above; `race` and `payer_code` are not model inputs.

Next: an A/A run through the full online stack to confirm the 5% level end to end, triggered
analysis promoted to the primary estimator in a future pre-registration, and an asynchronous shadow
call so that the client pays only for the assigned model.

*Reproduction.* The targets `build`, `up`, `train`, `simulate` and `analyze` of the `Makefile`
(the same in `tasks.ps1` on Windows; arguments in the README) replay an experiment and rewrite
`reports/results/*.json`, the source of the experiment numbers above; `promote` and `rollback` move
the alias. Both experiments are archived under
`reports/exp1/` and `reports/exp2/`.

// ---------------------------------------------------------------- refs
#heading(numbering: none)[References]
#set text(size: 8.4pt)
#set par(justify: false, leading: 0.45em, spacing: 0.42em, hanging-indent: 1.3em)

[1] B. Strack, J. P. DeShazo, C. Gennings, J. L. Olmo, S. Ventura, K. J. Cios, J. N. Clore. Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. _BioMed Research International_, 2014, Article ID 781670.

[2] P. C. O'Brien, T. R. Fleming. A multiple testing procedure for clinical trials. _Biometrics_ 35(3):549-556, 1979.

[3] K. K. G. Lan, D. L. DeMets. Discrete sequential boundaries for clinical trials. _Biometrika_ 70(3):659-663, 1983.

[4] R. Johari, P. Koomen, L. Pekelis, D. Walsh. Peeking at A/B tests: why it matters, and what to do about it. _Proc. KDD_, 2017, pp. 1517-1525.

[5] A. Deng, Y. Xu, R. Kohavi, T. Walker. Improving the sensitivity of online controlled experiments by utilizing pre-experiment data. _Proc. WSDM_, 2013, pp. 123-132.

[6] R. Kohavi, D. Tang, Y. Xu. _Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing_. Cambridge University Press, 2020.

[7] W. R. Thompson. On the likelihood that one unknown probability exceeds another in view of the evidence of two samples. _Biometrika_ 25(3/4):285-294, 1933.

[8] D. J. Russo, B. Van Roy, A. Kazerouni, I. Osband, Z. Wen. A tutorial on Thompson sampling. _Foundations and Trends in Machine Learning_ 11(1):1-96, 2018.

[9] K.-Y. Liang, S. L. Zeger. Longitudinal data analysis using generalized linear models. _Biometrika_ 73(1):13-22, 1986.
