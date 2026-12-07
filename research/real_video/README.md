# Visual recovery — running on actual video data

This is an offline research prototype, not a safety-certified detector. A geometry-only interpolation is never emitted as a new person box. A weak full-image proposal already has image evidence; a new local proposal must be detected in an actual crop. The original high-confidence observations remain unchanged.

## Dependencies and run
Python 3.12. Install CPU Torch from https://download.pytorch.org/whl/cpu, then:
```bash
pip install -r research/selective_recovery/requirements.txt trackers==2.7.1 ultralytics==8.3.200
python -m pytest -q research/real_video/test_visual.py
python research/real_video/run_visual.py benchmark --mot-root ./data/mot --output ./visual_results
```
This downloads the documented MOT17 validation assets and uses seven 64-frame clips. It is an exploratory evaluation on previously studied scenes, not independent railway validation.

## Use your own real railway data
Create a local manifest JSON:
```json
{"schema":"real-video-1","clips":[{"clip":"clip-01","group":"recording-A","role":"fit","frames_dir":"local/clip-01","labels":"local/clip-01-labels.json","frames":["000001.jpg","000002.jpg"]}]}
```
The sample shows one clip only; the actual manifest must contain at least two distinct recording groups in each of fit/tune/test. All adjacent parts of one recording must remain in one group. Every frame is explicitly labeled, including negatives. Example labels:
```json
{"000001.jpg":[[30,50,20,60]],"000002.jpg":[]}
```
Boxes are top-left x,y,width,height in original-image pixels for all scored visible persons. The order of frames is explicit. Do not select frames by detection performance. Do not include sealed B7 test clips.
```bash
python research/real_video/run_manifest.py --manifest railway_manifest.json --weights yolov8n.pt --output railway_results
python research/real_video/run_visual.py infer --frames ./new_video_frames --weights yolov8n.pt --model railway_results/verifier.joblib --output local_predictions.json
```
Use zero-padded chronological filenames in the inference folder. Pass separate clips rather than concatenating unrelated recordings. Only load a trusted verifier produced by this code. The same detector checkpoint hash is required. The manifest runner uses one threshold that satisfies the FP cap on each tune group; budget transfer on test is explicitly audited. It is not a statistical risk guarantee. The optional fixed-identity tracking context is used only for evidence; no new tracking ID is claimed for recovered boxes. No raw images or labels in exported benchmark artifacts. No claim of superiority until real test results are available.
