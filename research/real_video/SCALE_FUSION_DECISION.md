# Scale experiment complete; single fusion candidate in development

Verified completed run48115466183 all four shards 16192739339/16193695922/16193227230/16194306053 and summary16194057907. Independently re-aggregated exact 144 disjoint IDs, all 236 GT, all per-group counts and all baseline comparisons; complete. RAIL-BENCH cohort already inspected: exploratory, not a fresh independent test.

| Frozen method | threshold | TP | FP | FN |
|---|---:|---:|---:|---:|
|v8n full896|.25|70|17|166|
|v8s full896|.40|75|4|161|
|v8s full1280|.40|98|8|138|
|v8s full1792|.40|116|10|120|
|v8s tile896|.40|117|39|119|
|M7 full1792|.40|72|20|164|

Matched nominal input pixels full1792 vs four tiles896. v8s geometric capacity192 vs193, both post-NMS capacity164; fixed FP localization5 vs30, respectively. Fixed .40 full1792 vs full896 increases TP by41 with6 additional FP; no uniform per-group dominance, no claim new algorithm. Retrospective full1792 cap17 gives124/17 at .30 (not deployable calibrated policy). v8s CPU timing192.59s full1792 vs192.56s tiled, compared 48.84s full896. Timings are runner-specific. Do not retain M7 merely because it was our method.

Candidate: scale_fusion.py, commit1e92e72188d156319c2ba5659d6e1e341dcdd3d9, run48118799850. One frozen v8s at896+1536, scale-conditioned geometric agreement and score, same nominal pixel budget as full1792 (1.53% less); controls simple union and uniform fusion; existing 144 frames only development. Tests11/11. Two completed shards independently verified (0/1 artifacts16194566311/16195250281,80 frames111 GT, same fixed baseline counts). At .40 full1792 57/5/54, full1536 55/8/56, union56/9/55, uniform56/12/55, proposed56/11/55. Retrospective cap5 full1792 57/5, proposed39/1. This is not a positive quality result. Do not change fusion parameters on these frames to create a favorable test. Finish remaining shards and groupwise CV; if no substantive gain, reject this candidate rather than make it the article. Actual latest job snapshot [["verify",147663432424,"completed","success"],["score (0)",147663625186,"completed","success"],["score (3)",147663625326,"in_progress",null],["score (2)",147663625363,"in_progress",null],["score (1)",147663625550,"completed","success"]]. No additional learned architecture launched.

Fresh external candidate RailGoerl24: official catalog ID0243de33-df91-47f0-a092-f3006e400c90, metadata success, CC0 1.0, annotated RGB resource ec69888c-ead3-4486-98d2-b1908e3dcbaa, 12,205 frames/33,556 person boxes from paper DOI10.1109/ERAS63351.2025.11135724. Header probe run48119324248 returns HTTP200 HTML (no archive bytes), so data access is NOT established. No access bypass. ROD public page returns403 from runner; authors' Google Drive page is HTML, source/license/label completeness not verified. These are candidates, not additional completed dataset evaluations. Existing UAV-RSOD prior310/315 originals,30 GT, one source group, already inspected; not a new held-out source. Need authorized archive acquisition or a fresh verified source. No article/main/sealed data changes.

## Completed fusion decision: reject
Run48118799850 all jobs successful; artifacts16194566311/16195250281/16195675103/16193453389 and summary16195410739. Independent re-aggregation verified 144 unique IDs, all 236 GT, all per-group/fixed/grid values exactly and all36 leave-one-recording-out calibration policies. At fixed .40, full896 75/4/161, full1536 112/11/124, full1792 116/10/120, simple union115/13/121, uniform114/19/122, proposed114/18/122. At retrospective equal10 FP budget, full1792 116/10 vs proposed104/8 and uniform105/8; diagnostic only. Strict leave-one-recording-out full1792 121/17/115 vs proposed97/5/139; pooled proposed104/8/132, no strict eligible fold for proposed. Times full1792 173.38s, proposed158.51s; runner-specific. Candidate fails quality objective and does not justify further tuning on this cohort. Do not retain it in article as a positive method. Full high resolution remains the baseline, not a novel contribution.
