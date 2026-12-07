# High-resolution motion verifier

Offline research prototype. It re-ranks existing person proposals from YOLOv8n at 896 using spatial and motion-compensated temporal evidence; it does not invent bounding boxes. Use the same frozen checkpoint hash as run_motion.py.

Run the benchmark and fit the verification model:
```bash
python research/real_video/run_motion.py --mot-root ./data/mot --output motion_results
```
Then use a chronologically ordered clip with zero-padded frame filenames:
```bash
python research/real_video/motion_infer.py --frames ./frames --weights yolov8n.pt --model motion_results/model.joblib --output detections.json
```
The inference command uses the selected tuning-only policy by default; --method raw or any named comparison method allows controlled evaluation. It uses overlapping chunks with temporal radius two, so no frame is duplicated in the output. Only load trusted model artifacts. The method is offline and needs future frames; it is not a safety-certified detector. A 1% budget denotes an observed tuning-set constraint, not a guarantee on unseen scenes. Use actual experimental evidence rather than the existence of this command to assess effectiveness.
