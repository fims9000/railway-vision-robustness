# Joint temporal feature integration V3 — prospective development lock

V2 failed the railway calibration despite improvement on MOT09. Do not
reuse its rejected output head or modify its thresholds. In V3, apply
causal aligned feature fusion to backbone outputs at strides 8,16,32
before the ordinary YOLOv8s Neck, then jointly optimize layers10–22
(except fixed DFL projection) and the residual fusion projections. Frozen
backbone and BN running buffers. Native dense Detect geometry, class scores,
native decoding/NMS; no extra accepted boxes or second-stage logits.
Align the previous raw backbone maps to current using checked bidirectional
DIS; invalid pixels and absent/nonconsecutive context contribute exactly
zero. Learned visual and contextual compatibility functions with product
T-norm combined with geometric alignment quality vs additive-logit
attention. Values learned by native detection loss, not independently
calibrated membership probabilities. Signed residual, zero initial output
projection. Native control no fusion, spatial control identical parameterized
module with local current-frame averaged features. All modes use same
person-only native classification and native box/DFL loss with ignore/padding
mask; positives override the ignore mask. No claim that masking solves
annotation completeness. Same data, optimizer step count, epochs, source
split, seeds 42/43. Additional FLOPs are reported, not equal compute claims.

Reuse exact V2 fit 946 and internal validation 180 identities from its
receipt; 576 MOT17 fit frames in contiguous clips, 370 public RailBench
training images without verified sequence context (temporal variants have
identity fusion there), validation MOT05 96 and 84 rail images. No Freight
training, no new independent railway source, no access to sealed OSDaR.
Frozen backbone temporary fp16 disk cache, train 768; evaluation 1792
(explicit resolution mismatch). Four epochs, batch4 gradient accumulation,
native lr5e-5, gate lr3e-4, AdamW, seed-order and 20% context dropout fixed.
Use checkpoint at epoch2 or4 selected on separate validation at .4 by TP
shortfall first then FP excess/total FP/TP; report both. All eight fitted
models before prospective four-group Freight calibration. Require one
common temporal mode to pass in BOTH seeds: per-group TP >= optimized raw,
per-group FP <= raw .4; >=30% pooled FP reduction vs optimized raw; strict
Pareto improvement over ordinary trainable native and spatial controls.
Choose only among predeclared thresholds. No new challenge runs unless
gate passes. Still a development screen; fresh verified annotated railway
sequences needed before final generalization claim.

No article claim based on implementation alone. Previous M7 / V1 / V2 results
preserved. Main, B7, sealed test unchanged. No raw image or feature export.
