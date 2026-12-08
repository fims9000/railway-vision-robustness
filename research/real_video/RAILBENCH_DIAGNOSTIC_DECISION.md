# Frozen external failure diagnosis — verified 2026-12-08

Original RAIL-BENCH run48111405587 COMPLETE: 144 frames, 236 GT, 3 documented source videos. Artifact16190662397. Diagnostic run48113761017 all jobs success; summary16191677578, shards16191871645/16193335577/16193196246/16192271912. Independently re-aggregated all four ZIP artifacts: exact plan hash, 144 disjoint completed IDs, exact original per-group fixed TP/FP/FN/FP-category counts, all totals and all diagnostic per-group fields equal official summary. This is a new frozen inference replay plus artifact-level independent verification, not new independent-source validation.

| Method | all geometry | person score >.01 | class winner | post NMS | fixed TP | fixed FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
|raw25|141|124|121|110|70|17|166|
|larger25|158|143|140|130|92|16|144|
|larger40|158|143|140|130|75|4|161|
|neck30|114|70|70|65|38|8|198|
|M2b pooled|117|80|80|71|45|23|191|
|M6 pooled|124|84|84|80|31|5|205|
|M7 pooled|110|77|77|74|42|14|194|
|M7 uncorrected at .40|110|76|76|73|41|not exported|195|
|M3score|141|133|129|118|69|16|167|

Cardinality losses M7: 126 geometric, 33 floor, 0 class winner, 3 NMS/caps, 32 working threshold, sum194. Raw:95/17/3/11/40. Larger:78/15/3/10/38. Losses are differences of maximum matching capacity over nested candidate sets; not unique causal attribution to individual persons. M7 geometry same before/after corrector, disabling correction changes fixed TP only 42->41; geometry degradation occurs in learned detector, not the inference residual itself. Size at full896:159 small (<32px),74 medium,3 large. Individual small-GT geometric coverage raw68, large82, neck44, M7 38; at fixed threshold raw16, large33, M7 3. Individual coverage is not one-to-one TP. The results identify scale/localization and score degradation; they do not prove which architectural training choice caused it. No universal superiority or deployment claim.

Next actual experiment scale run48115466183, commit7b3469d95aa1f964ede171af373169e777588790: fixed full896/full1280/full1792/tile896 controls, M7 full896/full1792/tile896, exact baseline replication, same nominal pixels for 4×896 and1792, timings. Already-inspected external cohort is exploratory only. See SCALE_DIAGNOSTIC_PROTOCOL.md. New selected method must be evaluated on fresh source, not recycled as independent proof.
Original fit annotation audit run48114647634 uses exact84 frames, frozen n/s consensus unmatched to labels, actual sampled-negative anchor overlap; human review required, agreement not ground truth, no relabeling or training. Wait gate avoids further Zenodo concurrency. No new article or main/sealed data edits.

M8 audit now four completed folds/seeds: 24 trained weights SHA,32 policies,288 fixed count checks,11 exact group identities. Fold1 seed42 native90/7/162 vs M7 69/7/183 vs M8 67/5/185; seed43 native100/24/152 vs M7 87/10/165 vs M8 84/11/168. Both strict selected larger. Fold2 seed42 job147592392660 failed during acquisition HTTP429 Retry-After=0 (no model training); direct rerun rejected403 while original still running. Bounded recovery run48115788506 is real CI, one retry of verified transport-only failed jobs after original ends, honors cooldown, no scientific failure retries; job-scoped Actions write permission, exact fixed run IDs. It may fail if repository permissions or data availability prevent retry. After successful recovery it retries only dependent prerequisite failures, not actual inference/algorithm failures. No claim M8 complete.
