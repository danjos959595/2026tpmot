# FastTracker method (server ~0.74)

- Server score file: `submission_results_from_eval_server/submission_fd_epoch100_fasttracker_/scoring_result/scores.json`
- Server MOTA: `0.7370867768595042` (rounded to `0.74`)
- Server IDF1: `0.6936670458854759`

## Model

- Detector family/run name: `fd_epoch100` (base submission source: `submission_fd_epoch100_1280_iou05_b`)
- In-code default model reference in this repo: `fd_epoch100.pt`

## Submission file

- Exact evaluated zip: `submission_fd_epoch100_fasttracker_.zip`
- Alias/final packaged zip with same 6 MOT txt outputs: `submission_fd_epoch100_fasttracker_v3_balanced.zip`

## Exact method

- Script: `tools/targeted_fix_v3_fasttracker.py`
- Applied run config: `runs/targeted_fix_v3_fasttracker_nohog_cpw/params.json`
- Method summary:
  - FastTracker-inspired tracklet refinement
  - Fixed released per-sequence merge settings for seq17 and seq66
  - center-proximity term available in script, but selected best-balanced config used `cp_weight=0.0`
  - no HOG ReID (`use_hog_reid=false`)
  - source predictions came from `submission_fd_epoch100_1280_iou05_b`
  - released reproduction path does not require pseudo labels
