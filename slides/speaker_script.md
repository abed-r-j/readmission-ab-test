# Speaker script

Readmission A/B test, Group 3 (Abed El Rahmane Jaafir, Ghandi Mahmoud, Ghadi El Basha).
The text below is identical to the speaker notes of `readmission_ab_test.pptx`; both are written by
`slides/build_deck.py`, and every number is read from the JSON result files.

Total: 1994 words, about 14 minutes at 140 words per minute.

| Block | Speaker | Slides | Words | Content |
|---|---|---|---|---|
| 1 | Abed | 1-6 | 685 | problem, platform, design constraints, pre-registration, peeking |
| 2 | Ghandi | 7-12 | 672 | experiment 1, guardrail failure, dashboard defect, root cause, confirmatory run, final dashboard |
| 3 | Ghadi | 13-18 | 637 | promotion, triggered analysis, bandit, limitations, decision (the last slide is a backup) |

## Slide 1. The challenger won the A/B test twice. We shipped it once.

*97 words*

[Abed] Good morning. We are Group 3: I am Abed, with Ghandi and Ghadi. Our project is P2, the A/B test of a new readmission model. We will tell you what happened when we ran one properly. The short version: the challenger won the experiment, we refused to ship it, we found out why it was slow, we fixed that without touching the model, and we ran a second, pre-registered experiment before promoting it. I take the problem and the design. Ghandi takes the two experiments. Ghadi takes the promotion, what else we learned, and the limits.

## Slide 2. At a fixed 15% call capacity, the better ranking is worth about 0.3 points of readmission rate

*115 words*

[Abed] The call centre can phone fifteen percent of discharged patients, whatever the model. So both arms place the same number of calls, and the only thing that changes is who gets called. On the test split, 10,499 patients with a base rate of 8.63%, the champion, a logistic regression on six features, catches 20.6% of the true readmissions in its top fifteen percent. The challenger, gradient boosting on all features, catches 32.1%. We assume a call avoids a flagged readmission with probability 0.30. Multiply the three factors on the right, taken from the validation split, and the expected effect is minus 0.29 points. That is small, and it drives every design decision that follows.

## Slide 3. Assignment is a pure hash, the first exposure wins, and a failing arm never falls back to the champion

*112 words*

[Abed] This is the platform: one image for all Python services, on one laptop. Three decisions matter. First, assignment is a pure function of the salt and the user id, a sha256 hash, so the router does not need the log to route a returning patient. The log is there to verify stickiness. Second, the first exposure wins and is written once to SQLite, together with the shadow score of the other model. Third, if the assigned variant fails, the router returns the error. It never serves the champion instead, because that would move treated patients into control. The analyzer recomputes the statistics from the log and exports them as Prometheus gauges.

## Slide 4. At the real intake the test takes 38 years, and the obvious replay shortcut gives 85% false positives

*132 words*

[Abed] Before any traffic, the power analysis gave us a problem. Detecting minus 0.29 points with 80 percent power needs 133,774 patients per arm. At the real intake of about 7,000 patients a year, that is 38 years. So the simulator has to draw test patients with replacement. The obvious implementation hashes the real patient id. Our A/A study shows what that does: at one million draws the naive z-test rejects 85% of the time. A cluster-robust test restores 5.8%, but its detectable effect plateaus at 1.73 points, about 6 times too large. So the unit of randomisation is the virtual patient, patient number plus clone index: the hash by patient that the brief asks for, applied to the unit that is independent. We still report the cluster-robust interval as a check.

## Slide 5. Every rule that could change the answer was fixed and tagged before the first request

*117 words*

[Abed] Everything on this slide was committed and tagged prereg-v1 before the first request, and the analysis code reads the same constants as the services. Two-sided alpha of 0.05. 180,000 patients per arm over 28 simulated days: a minimum detectable effect of 0.30 points at 90 percent power needs 172,338, and the plan gives 90% power for the expected effect. Four looks, at days 7, 14, 21 and 28, with O'Brien-Fleming boundaries from 4.33 down to 2.01. Four guardrails: sample ratio, latency, capacity parity and sticky assignment. And the decision rule. Please keep rule 3 in mind: if the boundary is crossed in favour of B but a guardrail fails, we keep A, fix B and re-test.

## Slide 6. Four O'Brien-Fleming looks hold false positives at 4.6%; stopping at the first significant day gives 27.5%

*112 words*

[Abed] Why four looks and not a daily check? We simulated 20,000 A/A experiments of our exact size. If we stop at the first day where p is below 0.05, the false-positive rate is not 5 percent, it is 27.5%. The four O'Brien-Fleming looks hold it at 4.6% and keep 90.5% power, against 91.1% for a single final look, and under the true effect they stop early in 69% of the runs. The always-valid p-value allows daily looks at 1.3%, but its power falls to 69%. So the four looks decide, and the always-valid p-value is what we are allowed to read between looks. Ghandi will show you what the experiment said.

## Slide 7. Experiment 1: B lowers readmissions by 0.34 pt (95% CI 0.17 to 0.52), boundary crossed at look 3

*97 words*

[Ghandi] Thank you Abed. Experiment 1. 360,000 virtual patients, split 179,907 against 180,093, sample-ratio p-value 0.76. The readmission rate is 8.12% under A and 7.78% under B. The effect is minus 0.34 points, with a 95 percent interval from minus 0.52 to minus 0.17, and z equals -3.81. On the chart, the squares are the pre-registered looks. The first two do not cross. The third does: z of -2.49 against a boundary of 2.36. The simulator's ground truth, minus 0.30, is inside the interval. On the primary metric the challenger wins. We still did not ship it.

## Slide 8. The challenger won the experiment and we still kept the champion

*124 words*

[Ghandi] The pre-registration has four guardrails, and one of them failed. Sample ratio, capacity parity, with 14.7% against 14.5% of patients flagged, and stickiness all passed. Latency did not. On the batch replay, the p95 of the challenger's calls was 327.5 milliseconds against 190.3 for the champion. The difference is 137 milliseconds, with a bootstrap interval from 118 to 153, against a budget of 100. To be exact: the pre-registration names two latency measurements without saying which one decides, and on single requests B was inside the budget, at 74 milliseconds through the router. We applied the stricter reading. Rule 3 then applies as written: keep A, fix B, re-test. The model won and we still said no. The result is archived in reports/exp1.

## Slide 9. The live dashboard said Ship B while the report said keep A: two code paths gave two decisions

*112 words*

[Ghandi] Experiment 1 gave us a second finding, about our own platform. This is the Grafana verdict row at the end of experiment 1. It says Ship B. The offline report, on the same exposure log, said keep A. The cause: the live analyzer had its own decision logic. It used the always-valid p-value as a shortcut for the outcome, and it did not apply the guardrails. Two code paths, two decisions. The fix is structural. The rule now lives in one place, readmit_ab/stats, and both the analyzer and the offline analysis call it, with the pre-registered looks. Replayed on the log of experiment 1, the analyzer now answers Keep A, guardrail.

## Slide 10. The latency came from input validation, not from the model: an exact fast path cut B's p95 from 70 to 9 ms

*121 words*

[Ghandi] Then the latency itself. We profiled the challenger, and the trees were not the problem. The scikit-learn pipeline spends about 50 milliseconds per call on per-column input validation, whatever the batch size: about 50 milliseconds for one row, 57 for 512. So we left model version 2 untouched and changed only the serving path. At load time the service compiles a scorer from the fitted pipeline, with its own encoding and a direct call of the fitted trees. It then checks itself against the registered pipeline on a probe set, with a tolerance of ten to the minus twelve and identical flags, and falls back to the pipeline otherwise. On single requests, B's p95 went from 70 to 9 milliseconds.

## Slide 11. The pre-registered replication reproduced the effect and passed every guardrail: ship B

*106 words*

[Ghandi] The scores are unchanged, so re-analysing experiment 1 would prove nothing. Amendment 1, tagged prereg-v2 before any new traffic, defines an independent replication: new experiment id, new salt, new seeds, the same sample size, looks and rules, and it states that both latency measurements must pass. The result is the right-hand column. Effect minus 0.32 points, interval minus 0.50 to minus 0.15, boundary crossed again at look 3. Sample-ratio p-value 0.47, no sticky violation, no serving error. The batch p95 difference is 22 milliseconds instead of 137, and single requests through the router take 15 milliseconds at p95. Every guardrail holds. Rule 2: ship B.

## Slide 12. The final dashboard now reaches the report's verdict from the same looks and the same guardrails

*112 words*

[Ghandi] And this is the dashboard at the end of experiment 2, with the corrected analyzer. The verdict row says Ship B, with the effect and its interval. Below it is the panel we added: the four pre-registered looks, z against the boundary, so the viewer sees which evidence decided. Look 3: -3.05 against 2.36. Next to it, the guardrail tiles for latency and capacity, the sample-ratio statistic and zero sticky violations. The point is not that the dashboard is green. The point is that it can no longer disagree with the report, because both call the same code. We will show it live in the demo. Ghadi continues with the promotion.

## Slide 13. Promotion is one alias move: the champion service swapped to v2 without restart, and rollback is one command

*110 words*

[Ghadi] Thank you Ghandi. Both variant services follow registry aliases and poll them. So promoting B is one pointer move: the champion alias goes from version 1 to version 2. The champion service picked up version 2 and swapped it in, with no restart and no rebuild. The command is guarded: it reads decision.json and refuses unless the recorded decision is ship B for the experiment the stack is configured for. It stores the previous champion version as a tag, so rollback is the same command with one flag. Seven alert rules watch the experiment itself, starting with sample-ratio mismatch and sticky violations, and each one has a runbook entry.

## Slide 14. The 20% of patients the two models flag differently carry the whole effect: 3.4x fewer patients needed

*113 words*

[Ghadi] Three things we learned beyond the decision. First, sensitivity. Because the router logs the shadow score, we know which patients the two models flag differently. That is 20% of patients, and they are the only ones whose outcome can differ between the arms. Analysing them alone and scaling back gives minus 0.34 points with a half-width of 0.097, against 0.177 for the primary test. That is 3.4 times fewer patients for the same precision. CUPED on the champion score gains almost nothing, because that score correlates only 0.06 with the outcome. All five estimators cover the ground truth. The triggered estimate was pre-registered as secondary, so it informs and does not decide.

## Slide 15. Thompson sampling costs 226 extra readmissions over 56 days, against 538 for test-then-commit

*104 words*

[Ghadi] Second, the bonus: a Thompson-sampling bandit on the same simulator, over 56 days and 720,000 patients, with outcomes arriving 2 days late. Regret is counted in extra readmissions compared with always serving B. A permanent 50/50 split costs 1,071. A 28-day test followed by a commit costs 538. Thompson sampling costs 226, and it ended on the wrong arm in none of 500 runs. So for patients the bandit is cheaper. We still ran the fixed design, because a pre-registered test gives a clean interval and a guardrail verdict, while adaptive allocation needs inverse-propensity estimates. The router logs the propensity for that purpose.

## Slide 16. What this does not show: the clinical effect is an assumption, and replay cannot beat 10,499 real patients

*120 words*

[Ghadi] Third, what this work does not show. The outcome is simulated. The 0.30 efficacy of a call is our assumption, so the platform and the statistics are real, but the clinical effect is not evidence. Virtual patients buy power for the simulated population only: the 10,499 real patients pin the effect to plus or minus 0.10 points, and beyond about 600,000 per arm the replay would be more precise than the population it replays. Batch latency is a proxy, the router is a single Python worker with a single SQLite writer, and the fast path relies on scikit-learn internals, which is why it checks itself at load time. Both models are weak rankers, and we ran no fairness audit.

## Slide 17. Decision: ship B. 32 fewer readmissions per 10,000 discharges (95% CI 15 to 50) under stated assumptions

*109 words*

[Ghadi] To conclude. The decision is ship B: 32 readmissions prevented per 10,000 discharges, with an interval from 15 to 50, about 492,000 dollars under a cost assumption of 15,200 dollars per readmission. Three things we would keep for any model release. One, write the decision rule before the traffic, including what happens when the metric wins and a guardrail loses. Two, one rule, one function: the dashboard and the report must share the code that decides. Three, when a guardrail fails, find the cause and replicate; do not re-analyse. Everything is in the repository, with the two pre-registration tags. Thank you. We are happy to take your questions.

## Slide 18. Backup: where each requirement of the P2 brief is answered in the repository

*81 words*

[Ghadi] Backup slide, for questions only. It maps each requirement of the P2 brief to the place in the repository that answers it: the split by patient, the offline check, sticky randomisation with the exposure log, the simulated outcome, the experiment design written before launch, the z-test with its interval, the sample-ratio check, the peeking simulation, the bandit bonus, and the deliverables. Every experimental result in this deck is read from the JSON result files by the script that builds it.
