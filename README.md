# TPMOT001 FastTracker server074 reproduction repo

This repository reproduces the exact FastTracker-style TP-MOT submission that was verified on the server as `submission_fd_epoch100_fasttracker_`.

GitHub remote:
- `https://github.com/danjos959595/2026tpmot`

Verified result:
- Server `MOTA`: `0.7370867768595042`
- Server `IDF1`: `0.6936670458854759`
- Server score file: `artifacts/server_scores.json`

What is included:
- Exact released refinement code in `method/targeted_fix_v3_fasttracker.py`
- FD dataset creation code in `fd_dataset/make_fd_dataset.py`
- FD dataset tutorial in `fd_dataset/README.md`
- Exact saved per-sequence parameters in `artifacts/released_params.json`
- Exact base submission inputs in `artifacts/base_submission/`
- Exact released submission outputs in `artifacts/released_submission/`
- Detector checkpoint metadata in `artifacts/detector_metadata.json`
- Detector checkpoint `weights/fd_epoch100.pt`

Quickstart:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/reproduce_from_saved_params.py \
  --source-dir artifacts/base_submission \
  --params artifacts/released_params.json \
  --out-dir outputs/reproduced_submission \
  --expected-dir artifacts/released_submission \
  --zip-path outputs/submission_fd_epoch100_fasttracker_reproduced.zip
```

The reproduction script applies the fixed released per-sequence parameters and checks file hashes against the bundled released submission.

Method summary:
- Detector: YOLOv11s checkpoint `fd_epoch100.pt`
- Base predictions: `submission_fd_epoch100_1280_iou05_b`
- Refinement: FastTracker-inspired tracklet merge scoring with temporal overlap gating, gap gating, IoU, center distance per frame, velocity extrapolation, and box size consistency
- Exact released config: `cp_weight=0`, `use_hog_reid=false`

Provenance note:
- The repository reproduces the released submission from the bundled base MOT files. It is therefore sufficient for exact output verification.
- The released reproduction path has no pseudo-label dependency.

FD dataset creation:
```bash
python fd_dataset/make_fd_dataset.py \
  --data-root /path/to/tmot_dataset_challenge \
  --output-root /path/to/tmot_dataset_challenge_fd \
  --recipe fd3_signed \
  --target thermal \
  --splits train val \
  --link-labels
```

This creates the 3-channel frame-difference inputs used by the detector checkpoint. The step-by-step explanation is in `fd_dataset/README.md`.

GitHub sharing:
- This repository is intended to be pushed to `https://github.com/danjos959595/2026tpmot`.
