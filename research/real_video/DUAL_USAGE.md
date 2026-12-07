# Shared-head prototype usage and resume checkpoint

The tone adapter comparison is complete and negative (tone_decision.md).
Run 47937092687 is the new shared-head experiment. It is not accepted until numerical output has been retrieved and checked. Source checkpoint b58aaeb7d9b3215130139fe39fe3e241790f7d91. All previous B7/main remain untouched.

Benchmark:
```bash
python research/real_video/run_dual_head.py --output dual_results
```
If successful, the benchmark produces specialist_head.pt (only adapted head state), policy.json and summary.json. The shared-forward implementation verifies actual feature and prediction equivalence with two independent forwards. To apply the experimental gate to local images:
```bash
python research/real_video/dual_infer.py --frames ./frames --weights yolov8n.pt --head dual_results/specialist_head.pt --policy dual_results/policy.json --output ./detections.json --method shared_head
```
Use a trusted checkpoint and exact original weight hash. The default CLI is a candidate method, not an accepted or safety-certified detector. Its policy uses the two validation-derived thresholds, not a probability calibration or a guaranteed FP cap. No original or specialist proposal is generated from coordinates alone. CLI integration has not yet been executed against the actual artifact.

Audit nuance: single-score fixed operating points use the stricter of the domain-wise TP-maximizing/FP-minimizing thresholds. This is feasible on tuning domains but can be more conservative than the optimal pooled choice. Retrospective matched-cap single-source comparisons enumerate exact score thresholds, so do not claim a pooled fixed-policy optimum or infer a win from weaker fixed baselines alone. Gate methods use a 15x15 grid, not exact all-score search. Next after run completion: read all DUAL_SUMMARY/DUAL_META and artifact status; compare equal-threshold vs independent gate vs strong controls, per-domain and group effects, and shared runtime. If benefit is not sustained, do not report positive results based on a single operating point or search on test. No manuscript changes.