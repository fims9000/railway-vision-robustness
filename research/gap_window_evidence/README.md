# Gap-window recovery: literature-grounded exploratory decision (2026-12-07)

## Nearest work and boundary of novelty
- StrongSORT++ (2022), AFLink/GSI: https://arxiv.org/abs/2202.13514
- Lifted disjoint paths (2020): https://proceedings.mlr.press/v119/hornakova20a.html
- OCAFI (2025): https://doi.org/10.1080/23311916.2025.2532808
- Sentinel (2026): https://doi.org/10.1038/s41598-026-43938-2
- FC-Track (2026): https://arxiv.org/abs/2603.12758
- FeatureSORT (2026): https://doi.org/10.1016/j.patcog.2026.113148
- DualTTrack (2026): https://doi.org/10.1016/j.ipm.2026.104843
- Tracking-by-detection survey and controlled experiments (2026): https://arxiv.org/abs/2609.08265
- Beyond Leaderboard Scores (2026): https://arxiv.org/abs/2610.01682
- RAIL-BENCH (2026, accepted WACV 2027): https://arxiv.org/abs/2604.22507
- Phys-3D railway platform tracking (2026): https://doi.org/10.5220/0014414700004084
- Average delay (2019): https://doi.org/10.1109/ICCV.2019.00066
- nuScenes longest-gap duration: https://www.nuscenes.org/tracking
- Age of Information (2021 survey): https://doi.org/10.1109/JSAC.2021.3065072

A comprehensive priority claim is not established by this targeted search. The triangular cost is equivalent to accumulated run age with zero age on successful observations; neither time-aware evaluation nor interpolation is new. The narrower candidate contribution is allocation of uncertain restoration operations by marginal coverage of missed temporal subintervals, with an explicit false-positive/repair-count comparison and railway platform zone stratification. The implemented score is a surrogate using uncertified logistic scores and cardinality budgets, NOT a calibrated FP guarantee. It is offline (future endpoints).

## Executed evidence
Initial pilot run 47884448049 (962 evaluations); dense sensitivity 47884968752 (5994 evaluations, 20 count fractions and three baselines including static q*r*(L-r+1)). These are 74 repeated source scenarios, not 5994 independent videos. All are exploratory on previously inspected data, including the four RailEye development sequences and MOT17 val seven FRCNN sequences for each of ByteTrack and OC-SORT. Railway corruption is simulated from annotations; MOT17 uses actual public detector and tracker outputs. RailEye safety-line labels: 725 positive object annotations out of 2483, checked against bbox row counts and MOT geometry; row ordering is assumed per paired annotation format, no labels in inference.

At 25% accepted-candidate budget ByteTrack, confidence-only -> window selection: 54 -> 64 recovered TP, 63 -> 53 added FP, 125 -> 798 eliminated windows. Dense strongest feasible static-center baseline at 20% eliminates 308 windows at 94 accepted/48 FP vs 798 at 117/53; these share upper bounds, not equal realized cost. The total base loss is 2628103, so 798 is just 0.0304% of all base windows. At .50 ByteTrack 1076 vs 790 windows eliminated (105 vs 102 additional FP); at .75 1198 vs 2995, worse. OC-SORT at .25 is slightly worse, .50/.75 better on the same descriptive envelope. On controlled RailEye .25 same 568 accepted boxes, window loss reduction 2645 vs 1536 (zone 494 vs 208), but FP 128 vs 50; no equal-realized-FP superiority. Overall seven of nine fixed comparisons reduce window loss vs the best baseline under both upper limits, two do not. This does not establish a general advantage, nor a railway detector result.

Prior B7 and v2/v3 evidence unchanged. Proposed short article can be centered on conditional benefit and limits of selective continuity recovery, only if independent actual railway outputs and a fixed stronger-baseline comparison support it. Do not tune on inspected scenes; next prospective test should use new annotated source, evaluate common detection proposals/identities, report HOTA/IDF1, FP/FN and temporal gap loss/longest gap with per-sequence variation. A causal variant would be necessary for online claims. The current evidence supports an internal concept note, not a finished submission.

Reproduce via the two fixed workflow runs: https://github.com/fims9000/railway-vision-robustness/actions/runs/47884448049 and https://github.com/fims9000/railway-vision-robustness/actions/runs/47884968752.
