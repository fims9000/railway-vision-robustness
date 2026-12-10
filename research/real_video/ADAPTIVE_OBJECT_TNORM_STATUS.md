# Adaptive object-level T-norm execution checkpoint (2026-12-10)

## Scientific scope
Continue the user-clarified object-level method: same candidate supported by recognitions in distinct frames of one scene; use those detections only to propose a region; re-run the frozen detector on the actual target frame; emit only a real local detection. Do not replace this with global feature-map fusion or tracker-interpolated boxes.

## Locked adaptive candidate
Commit 3176e76 added `adaptive_object_tnorm.py`. It removes the fixed positive flow-quality .25 and projected-IoU .30 cutoffs, while preserving source confidence floor .025, two distinct support frames, same-scene +/-3 context, current confident-detection exclusion, four crops per schedule, frozen YOLOv8s1792 and crop detector640. Each candidate's two strongest evidence degrees are normalized by a finite-sample empirical CDF within the target frame and 1792-input object-height bins (<32, 32-64, >=64), shrunk by 8 toward the frame-wide CDF. Local crop confidence is normalized in the same +/-3-frame window and crop-input size bins. T-min and product are the two candidate conjunctions. Product/mean query schedules, fixed absolute T-norms, crop-only, mean controls and mean-ranked adaptive variants are explicit controls. This is unsupervised scene-relative membership, not calibrated probability; offline lookahead +/-3, not causal streaming.

Protocol: `ADAPTIVE_OBJECT_TNORM_PROTOCOL.md`. Unit tests: 21 passed in run48587649888 and again expected in v2.

## Execution history
- Initial runner `run_object_window_adaptive.py`, run48587649888, failed after its first scored clip because the new `output()` expects the full product/mean local dictionary, while runner passed only one schedule list. This is an interface bug, not a scientific failure. It also wrote `adaptive-window.json` while the first summary reader expected `window.json`.
- Fixed in v2 runner `run_object_window_adaptive_v2.py`: pass the full local dictionary. V2 summary reads `adaptive-v2-window.json`. V2 workflow is `adaptive-object-window-v2.yml`.
- V2 run id 48588522269. Verify job passed. MOT17-02 running. The acquisition gate waits until old run48587649888 completes, preventing concurrent MRSI/Zenodo acquisitions. MOT17 jobs do not use Zenodo.
- Do not use any incomplete v1 score artifacts. V2 run must finish tune groups, calibration, all challenge groups and summary before scientific conclusions.

## Fixed acceptance gate (unchanged)
Tune groups: four MRSI/Freight plus four Metro groups. Candidate chosen only on tune. Each tune group must have TP >= raw@.40 and FP <= raw@.40; pooled candidate must improve TP, not increase FP, reduce FN by >=10%, and strictly Pareto-dominate crop-only, mean, fixed minimum/product, and mean-ranked adaptive query controls. Coverage >=75% per tune group. Challenge uses frozen policy and is descriptive even if tune gate fails. No threshold tuning on challenge or RailGoerl25.

## Exact resume point
1. Wait for run48587649888 to complete so v2 acquisition gate opens.
2. Monitor v2 run48588522269; fix any execution defects without weakening scientific criteria.
3. When v2 finishes, download all `adaptive-v2-window-*` artifacts plus `adaptive-v2-window-policy`, independently verify raw replay, identity/hash accounting, group denominators, and the summary.
4. Only if the tune gate passes, interpret challenge transfer. Otherwise record rejection and move to a new independently annotated source; do not retune challenge.
5. RailGoerl25 96-frame sample remains development-only and unlabeled. Its automatic XML annotations are not ground truth. The existing blind-review archive is available, but no reviewed labels received. Do not claim TP/FP/FN for it.
6. No manuscript edit, no main/B7 change, no sealed OSDaR23 reserve access until evidence is audited.

## First v2 challenge audit: MOT17-02 (artifact 16424972546)
V2 run48588522269 MOT17-02 completed successfully with exact raw replay and frozen weights. Independent local aggregation of its two 48-frame clips: raw@.40 = 1045 TP / 105 FP / 1947 FN on 96 frames and 2992 GT. Adaptive-min and adaptive-product, at every threshold satisfying the pooled FP cap, both fall back to raw@.40 (1045/105/1947). Product-scheduled fixed crop-only reaches 1048/105/1944; mean-scheduled crop-only also 1048/105/1944. Fixed minimum reaches 1046/105/1946; fixed product 1046/105/1946. Thus the new unsupervised rank-normalized T-norm does NOT improve this held-out group at matched FP and is dominated by crop-only here. At permissive threshold .10, adaptive-min produced 504/110 on the first clip and 566/49 on the last, versus raw 485/78 and 560/27 respectively. The added detections came with 54 extra FP pooled, so this is not a useful operating point. Full curves are descriptive only and must not be used to select challenge thresholds.
Mechanism: clip first had 108 GT misses with >=2 detected neighbors, but only 23 were covered by product-ranked query regions and 22 by returned crop boxes; low-floor raw+crop oracle gain was 19. Clip last had 52 bracketed misses, 8 query-covered, 7 crop-covered; oracle gain 13. This points to same-object proposal/association coverage and false-positive ranking as bottlenecks, not merely fixed T-norm threshold transfer. All 96 small GT observations in the last clip remained missed at raw@.40. These are challenge diagnostics, not calibration or an independent source.
V2 run48588522269: verify PASS; MOT17-02 PASS; acquisition gate PASS after v1 run48587649888 completed; MOT17-09 and eight tune groups now running. Do not select or retune from MOT17-02. Wait for tune policy and full challenge summary.
