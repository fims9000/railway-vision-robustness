# Scientific decision: selective recovery v3

The research cycle is complete for the available data and predeclared configurations, but the general superiority hypothesis is NOT CONFIRMED.

The station-disjoint RailEye3D v2 controlled ablation reduced erroneous fragment pairs by 23.58% relative to local risk and retained 99.52% of restored true positives. Dense baseline comparison found 11.35% additional recovered TP at the two error upper limits, but failed the predefined 2 percentage point IDF1-style margin (loss 3.42 pp). The dense result is a descriptive matched-error frontier, not a deployment threshold learned on the test. The initial real MOT17 transfer worsened HOTA and IDF1 because it split existing tracker identities. Preserving whole tracks removed this degradation in a post-hoc exploratory repeat, but simple within-ID interpolation remained stronger. Ten of fourteen candidate pools were empty; the remaining four had only two-node paths. For such paths group risk equals local risk.

Independent full-track MOT20 external validation used the sole complete example tracker (MPNTrack) from the official TrackEval archive. HOTA changed 0.546659 to 0.546866 and IDF1 0.677565 to 0.678083; +35 TP, +13 FP, -13 ID switches. Group and local variants were identical. This is a negligible trade-off, not convincing evidence of group risk benefit. See external/manifest.json and the full metrics.

The v3 observation-weighted risk is mathematically invariant to a zero-error subdivision of a block, provided adjacent error scores and the fixed unit remain unchanged. The estimator is conditional on pure blocks and valid conditional marginal error probabilities; the actual scores are not certified calibrated. Invariance of the full pruned optimization is not guaranteed. The arbitrary scale unit 5 and budgets 0.05 and 0.20 were fixed before the new experiment.

On three RailEye development stations (540 comparisons), at beta .05 weighted-group wrong observation pairs decreased 2683 -> 2251, correct pairs 12008 -> 12132, but added false detections increased and IDF1-style slightly decreased. At beta .20 incorrect observation pairs increased 6808 -> 7205; the benefit was not consistent. These are exploratory development results, not a new held-out result.

On actual MPNTrack outputs with additional artificial fragmentation and deletions (first 120 frames per each of four MOT20 sequences, two seeds and two regimes, 16 scenarios, 192 comparisons), weighted-group beta .20 reduced wrong observation pairs 39349 -> 17620 relative to unweighted group, while correct pairs fell 1223145 -> 615969; HOTA fell 0.439599 -> 0.363425 and pooled IDF1 fell 0.447985 -> 0.339006. A global baseline at link threshold .55 achieved HOTA 0.677616 and IDF1 0.830308 with more incorrect pairs. Both weighted regimes were conservative; a general accuracy improvement is unsupported. All 128 MILP solves returned status 0. All nine software tests passed. HOTA is macro-averaged across the 16 scenarios in this controlled experiment; repeated corruptions are not independent video sequences. No source frames, annotations, or recoverable per-observation derivatives are published.

No further tuning on the already inspected scenes. A truthful paper may formulate the weighted-risk property and demonstrate the empirically observed recovery/identity-risk trade-off, but must not claim better actual railway detection. Any new detector claim requires independent actual railway images/detections, and a prospective new protocol. Main and B7 were left unchanged.

Runs:
- https://github.com/fims9000/railway-vision-robustness/actions/runs/47880982436
- https://github.com/fims9000/railway-vision-robustness/actions/runs/47882030595
- first weighted attempt 47881701193 stopped before evaluation because the expected LPC_MOT source was absent; the only complete source MPNTrack was used after documenting the availability amendment.
