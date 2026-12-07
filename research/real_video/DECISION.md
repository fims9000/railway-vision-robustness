# Actual image inference: preliminary decision

Status: prototype executed; railway validation and robust improvement NOT established.

The separate real-video pilot completed in run 47904480344 (commit d2bd35b3c50747e8b662613cf14752fcc022d7c7). Five mock unit tests passed, then COCO YOLOv8n and ByteTrack actually ran on 448 MOT17 RGB images. The 192 held-out-for-this-fit images contain 2054 scored person GTs. The scene groups were previously inspected in earlier detection-only experiments, so this is exploratory, not a fresh independent benchmark. The primary 1% added-FP budget is defined relative to baseline box count.

At validation-selected spatial_gb threshold:
- Baseline: TP 1168, FP 157, FN 886.
- Added: TP 32, FP 12, total TP 1200, FP 169, FN 854.
- Raw confidence lowering: added TP 3, FP 4.
- The selected model's gain is confined to scene 10 (32 TP/12 FP); scenes 11 and 13 contribute zero additions.
- The joint classifier adds 32 TP/7 FP, also all on scene 10, but was not validation-selected. Do not select it post hoc.
- No gap crops were scheduled in the three test clips. This run validates actual visual re-detection on weak proposals, NOT gap-driven recovery.
- 896 full-image / calibrated union control is now scheduled in run 47905507534. Do not claim superiority before reading its result. Pixel area is only approximate cost; inference time must be reported.
- Fixed thresholds are chosen on tune data; matched-cap test curves are descriptive only. Added-FP caps are not guaranteed under distribution shift.
- All metrics are custom scored-person IoU=.5 matching, not official MOTChallenge metrics; ignored-object predictions may be counted as false positives.

Railway blocker: acquisition run 47904406761 independently verified RailGoerl24 CC0 rights, but received 6781 bytes instead of the expected 4055218180-byte archive. No valid railway image was obtained. No sealed B7 data were opened. Do not accept restricted dataset terms on others' behalf. Keep the prior sealed railway protocol intact.

Acceptance for the user goal: meaningful improvement over strong high-resolution/appearance and tracking baselines on independent actual railway recordings, at pre-fixed operating thresholds and comparable computation; report group-wise TP/FP/FN and latency. Synthetic data, a successful unit test, or a single-scene gain cannot satisfy acceptance.

Reusable entry points: run_visual.py infer and run_manifest.py, with explicit recording groups; at least two groups in each fit/tune/test role. This is an offline prototype with future frames, not a causal or safety-certified detector.

The article is not to be finalized based on this pilot. Main and previous sealed evidence remain unchanged.
