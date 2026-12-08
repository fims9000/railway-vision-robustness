# Joint ranking: completed artifact-level audit (2026-12-08)

Run 48089544143, training commit bc799d37a89134cdfcfbdc018b2f77174245fbfc.
All 22 joint cohort checkpoints and corresponding 22 dense-ranking checkpoints independently read from downloaded GitHub Actions ZIPs. audit_joint_rank.py reruns the locked calibration using only the four tuning groups and verifies exact calibration digest, frame selection and exclusions, raw baseline counts, 425 fixed-threshold count comparisons, FP-category sums, and 366 unique selected IDs (71 scored tuning frames, 294 scored evaluation frames, one excluded frame). Aggregate results for all 28 method rows in each of four cohorts exactly equal official RGB and IR summary artifacts 16182962114 and 16184160345. This is artifact-level verification, not independent inference or model retraining. Script blob verified identical to the locally executed version (4136b9eef9461e3767087dcf751b7276f26f43df).

## Fixed policies and results
Strict calibration selects M3score, not M7. M7 threshold .65 was FP-feasible but fails per-group TP guard; its separately declared pooled policy .40 was chosen solely on tune data (62 TP/12 FP, vs M2b .25 68/15 and M6 .65 49/13). No test-derived selection.

|Method|RGB replay TP/FP/FN (126 frames, 121 GT)|RGB tail (96 frames, 107 GT)|IR replay (36 frames, 65 GT)|IR tail (36 frames, 80 GT)|
|---|---|---|---|---|
|raw25|69/43/52|55/29/52|44/4/21|57/5/23|
|larger25|75/43/46|57/28/50|48/5/17|65/9/15|
|neck30|69/1/52|53/5/54|16/3/49|22/4/58|
|M2b pooled|81/21/40|65/30/42|20/5/45|26/10/54|
|M6 pooled|62/2/59|51/4/56|17/2/48|21/5/59|
|M7 pooled|76/5/45|57/4/50|23/3/42|35/5/45|
|M7 strict FP-feasible|59/1/62|46/3/61|17/2/48|29/5/51|
|Selected M3score|68/38/53|55/33/52|44/3/21|56/6/24|

RGB combined (disjoint frames, same scene groups; descriptive): raw124/72/104, larger132/71/96, M2b pooled146/51/82, M6 pooled113/6/115, M7 pooled133/9/95. M7 reduces FP by 87.5% and FN by 8.65% against raw. Against M2b, loses 13 TP while eliminating 42 FP; against M6 gains 20 TP with 3 extra FP. No universal dominance. At retrospective raw FP budgets replay43/tail29: M6 83TP/32FP and 66/25; M7 81/38 and 65/23; M2b 82/42 and 61/21. These are diagnostic curves, not calibrated policies.

M7 pooled vs raw combined scene deltas (TP,FP): F7.11(-4,-14), F7.28(0,-16), F7.31(0,-17), F8.6(-1,-8), M20201112(-12,-10), M20201113(+21,+2), M20210226(+5,0). Only 3/7 groups show strict Pareto improvement, two are negative-only. Paired group bootstrap (100000 resamples, seed42; descriptive with only seven groups) gives marginal 95% delta TP interval [-35,62], delta FP [-97,-26]. IR transfer fails: M7 58 TP vs raw101 across both IR cohorts. Strict policy and prior scientific acceptance criteria NOT passed; independent RGB confirmation absent. This is a credible exploratory RGB operating-point trade-off, not a validated safety or generalization gain.

## Decision and next executable boundary
Do not tune M7 thresholds on test or select based on the pooled test success. Preserve all negative and favorable results. No main, B7, sealed test, or manuscript changes. Workflow job status at audit: []; both complete summary artifacts were already verified. Next: use a genuinely new annotated source or prospectively split unused training groups/frames for a fresh development-only protocol with larger balanced training and fixed independent evaluation. Existing OSDaR23 transfer blocked by official archive returning HTML/access page, not a model failure. Priority hypothesis for a separate experiment: retain original source representation via fixed base-teacher distillation/replay with valid annotations; balance per-domain group training and measure groupwise recall/FP, compare against matched longer native training and M6/M7. Do not start another same-test hyperparameter search. No new training in this audit.
