# FD dataset tutorial

This repository includes the exact FD dataset creation script used to build the detector input representation from raw thermal frames:
- `fd_dataset/make_fd_dataset.py`

What the script does:
- Reads grayscale thermal frames from `images/<split>/<seq>/thermal/`
- Builds a 3-channel frame-difference representation
- Writes RGB PNG files that can be consumed directly by Ultralytics YOLO
- Optionally symlinks labels into the generated dataset root

Recommended released setting:
- `--recipe fd3_signed`

`fd3_signed` creates:
- Channel 0: current thermal frame `I_t`
- Channel 1: signed difference `I_t - I_{t-1} + 128`
- Channel 2: signed difference `I_t - I_{t-2} + 128`

Example command:
```bash
python fd_dataset/make_fd_dataset.py \
  --data-root /path/to/tmot_dataset_challenge \
  --output-root /path/to/tmot_dataset_challenge_fd \
  --recipe fd3_signed \
  --target thermal \
  --splits train val \
  --link-labels
```

Expected output structure:
- `tmot_dataset_challenge_fd/images/train/...`
- `tmot_dataset_challenge_fd/images/val/...`
- `tmot_dataset_challenge_fd/labels/...` as symlinks when `--link-labels` is used
- `tmot_dataset_challenge_fd/fd.yaml`

To inspect the generated dataset with the bundled checkpoint:
1. Build the FD dataset with the command above.
2. Use the checkpoint metadata in `artifacts/detector_metadata.json` to match image size and training settings.
3. Generate detections or tracking results with your preferred Ultralytics inference pipeline.

For exact released submission reproduction in this repository, the FD dataset step is not required because the released base MOT files are already bundled in `artifacts/base_submission/`.
