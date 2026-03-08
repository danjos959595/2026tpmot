#!/usr/bin/env python3
"""
Targeted fix v3 (FastTracker-inspired):

1) Tracklet merge scoring with motion, overlap, size consistency.
2) FastTracker-style occlusion cue via center-proximity at boundaries.
3) Optional non-training appearance cue for large objects using HOG ReID.
4) Per-sequence parameter search against pseudo labels.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import motmetrics as mm


def load_mot(path: Path):
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if not r:
                continue
            rows.append((
                int(float(r[0])), int(float(r[1])),
                float(r[2]), float(r[3]), float(r[4]), float(r[5]),
                float(r[6]) if len(r) > 6 and r[6] else 0.0,
                int(float(r[7])) if len(r) > 7 and r[7] else 0,
                int(float(r[8])) if len(r) > 8 and r[8] else -1,
                int(float(r[9])) if len(r) > 9 and r[9] else -1,
            ))
    return rows


def save_mot(path: Path, rows):
    rows.sort(key=lambda x: (x[0], x[1]))
    with open(path, "w") as f:
        for row in rows:
            f.write(f"{row[0]},{row[1]},{row[2]:.1f},{row[3]:.1f},{row[4]:.1f},{row[5]:.1f},"
                    f"{row[6]:.2f},{row[7]},{row[8]},{row[9]}\n")


def build_tracks(rows):
    tracks = defaultdict(list)
    for row in rows:
        tracks[row[1]].append(row)
    for tid in tracks:
        tracks[tid].sort()
    return dict(tracks)


def track_velocity(frames, n=5):
    recent = frames[-n:]
    if len(recent) < 2:
        return 0.0, 0.0
    vx_sum, vy_sum, count = 0.0, 0.0, 0
    for i in range(1, len(recent)):
        dt = recent[i][0] - recent[i - 1][0]
        if dt <= 0:
            continue
        cx1 = recent[i - 1][2] + recent[i - 1][4] / 2
        cy1 = recent[i - 1][3] + recent[i - 1][5] / 2
        cx2 = recent[i][2] + recent[i][4] / 2
        cy2 = recent[i][3] + recent[i][5] / 2
        vx_sum += (cx2 - cx1) / dt
        vy_sum += (cy2 - cy1) / dt
        count += 1
    return (vx_sum / count, vy_sum / count) if count > 0 else (0.0, 0.0)


def iou_xywh(a_box, b_box):
    ax1, ay1, aw, ah = a_box
    bx1, by1, bw, bh = b_box
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def center_dist_xywh(a_box, b_box):
    a_cx, a_cy = a_box[0] + a_box[2] / 2, a_box[1] + a_box[3] / 2
    b_cx, b_cy = b_box[0] + b_box[2] / 2, b_box[1] + b_box[3] / 2
    return math.sqrt((a_cx - b_cx) ** 2 + (a_cy - b_cy) ** 2)


def center_proximity_xywh(a_box, b_box):
    ax1, ay1, aw, ah = a_box
    bx1, by1, bw, bh = b_box
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    smaller = min(aw * ah, bw * bh)
    return inter / smaller if smaller > 0 else 0.0


def parse_float_grid(text: str):
    vals = []
    for tok in text.split(","):
        tok = tok.strip()
        if tok:
            vals.append(float(tok))
    if not vals:
        raise ValueError(f"Empty float grid: {text}")
    return vals


def parse_int_grid(text: str):
    vals = []
    for tok in text.split(","):
        tok = tok.strip()
        if tok:
            vals.append(int(tok))
    if not vals:
        raise ValueError(f"Empty int grid: {text}")
    return vals


def cosine_sim(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


class HOGFeatureStore:
    """Lazy HOG extractor with small caches keyed by (frame, box)."""

    def __init__(self, img_root: Path, seq: str, min_area: float, patch_size: int = 64):
        self.min_area = float(min_area)
        self.patch_size = int(patch_size)
        self.thermal_dir = img_root / seq / "thermal"
        self.frame_paths = {
            i + 1: p for i, p in enumerate(sorted(self.thermal_dir.glob("*.png")))
        } if self.thermal_dir.exists() else {}
        self.hog = cv2.HOGDescriptor(
            _winSize=(self.patch_size, self.patch_size),
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9,
        )
        self._img_frame = -1
        self._img_cache = None
        self._feat_cache = {}

    def _load_frame(self, frame_idx: int):
        if self._img_frame == frame_idx:
            return self._img_cache
        path = self.frame_paths.get(frame_idx)
        if path is None:
            self._img_frame = frame_idx
            self._img_cache = None
            return None
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        self._img_frame = frame_idx
        self._img_cache = img
        return img

    def feature_for_row(self, row):
        fr = int(row[0])
        x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
        if w * h < self.min_area:
            return None
        key = (fr, round(x, 1), round(y, 1), round(w, 1), round(h, 1))
        if key in self._feat_cache:
            return self._feat_cache[key]

        img = self._load_frame(fr)
        if img is None:
            self._feat_cache[key] = None
            return None

        h_img, w_img = img.shape[:2]
        x1 = max(0, min(int(math.floor(x)), w_img - 1))
        y1 = max(0, min(int(math.floor(y)), h_img - 1))
        x2 = max(x1 + 1, min(int(math.ceil(x + w)), w_img))
        y2 = max(y1 + 1, min(int(math.ceil(y + h)), h_img))
        patch = img[y1:y2, x1:x2]
        if patch.size == 0:
            self._feat_cache[key] = None
            return None
        patch = cv2.resize(
            patch,
            (self.patch_size, self.patch_size),
            interpolation=cv2.INTER_LINEAR,
        )
        feat = self.hog.compute(patch)
        if feat is None:
            self._feat_cache[key] = None
            return None
        feat = feat.reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm <= 1e-12:
            self._feat_cache[key] = None
            return None
        feat /= norm
        self._feat_cache[key] = feat
        return feat


def merge_score(
    track_a,
    track_b,
    max_gap=200,
    max_overlap=0,
    cp_min=0.7,
    cp_weight=0.8,
    hog_store: HOGFeatureStore | None = None,
    hog_weight=0.0,
    app_sim_min=0.3,
):
    """
    Score whether two tracklets should be merged.
    Positive score means merge is recommended.
    """
    a_frames = {r[0] for r in track_a}
    b_frames = {r[0] for r in track_b}
    overlap_frames = a_frames & b_frames
    n_overlap = len(overlap_frames)
    if n_overlap > max_overlap:
        return -1.0, {"reason": "temporal_overlap"}

    a_last = max(r[0] for r in track_a)
    b_first = min(r[0] for r in track_b)
    a_first = min(r[0] for r in track_a)
    b_last = max(r[0] for r in track_b)

    if a_last < b_first or (a_last >= b_first and a_first < b_first):
        early, late = track_a, track_b
    elif b_last < a_first or (b_last >= a_first and b_first < a_first):
        early, late = track_b, track_a
    else:
        if track_a[-1][0] <= track_b[0][0]:
            early, late = track_a, track_b
        elif track_b[-1][0] <= track_a[0][0]:
            early, late = track_b, track_a
        else:
            return -1.0, {"reason": "interleaved"}

    early_sorted = sorted(early, key=lambda r: r[0])
    late_sorted = sorted(late, key=lambda r: r[0])
    gap = late_sorted[0][0] - early_sorted[-1][0]
    if gap > max_gap:
        return -1.0, {"reason": "gap_too_large"}

    a_box = (
        early_sorted[-1][2], early_sorted[-1][3],
        early_sorted[-1][4], early_sorted[-1][5],
    )
    b_box = (
        late_sorted[0][2], late_sorted[0][3],
        late_sorted[0][4], late_sorted[0][5],
    )
    iou_val = iou_xywh(a_box, b_box)
    cp_val = center_proximity_xywh(a_box, b_box)
    dist = center_dist_xywh(a_box, b_box)

    avg_w_a = np.mean([r[4] for r in early_sorted[-5:]])
    avg_h_a = np.mean([r[5] for r in early_sorted[-5:]])
    avg_w_b = np.mean([r[4] for r in late_sorted[:5]])
    avg_h_b = np.mean([r[5] for r in late_sorted[:5]])
    w_ratio = max(avg_w_a, avg_w_b) / max(min(avg_w_a, avg_w_b), 1.0)
    h_ratio = max(avg_h_a, avg_h_b) / max(min(avg_h_a, avg_h_b), 1.0)

    effective_gap = max(gap, 1)
    vx, vy = track_velocity(early_sorted)
    a_cx, a_cy = a_box[0] + a_box[2] / 2, a_box[1] + a_box[3] / 2
    b_cx, b_cy = b_box[0] + b_box[2] / 2, b_box[1] + b_box[3] / 2
    pred_cx = a_cx + vx * effective_gap
    pred_cy = a_cy + vy * effective_gap
    pred_dist = math.sqrt((pred_cx - b_cx) ** 2 + (pred_cy - b_cy) ** 2)

    score = 0.0

    if iou_val >= 0.5:
        score += 3.0
    elif iou_val >= 0.3:
        score += 1.5
    elif iou_val >= 0.1:
        score += 0.5

    dist_per_frame = dist / max(effective_gap, 1)
    if dist_per_frame <= 2.0:
        score += 2.0
    elif dist_per_frame <= 5.0:
        score += 1.0
    elif dist_per_frame <= 10.0:
        score += 0.3

    if pred_dist <= 20.0:
        score += 1.5
    elif pred_dist <= 50.0:
        score += 0.5

    if w_ratio <= 1.2 and h_ratio <= 1.2:
        score += 1.5
    elif w_ratio <= 1.4 and h_ratio <= 1.4:
        score += 0.5
    else:
        score -= 1.0

    if gap <= 5:
        score += 0.5
    elif gap <= 20:
        pass
    elif gap <= 50:
        score -= 0.5
    elif gap <= 100:
        score -= 1.0
    else:
        score -= 2.0

    # FastTracker-style occlusion signal from center-proximity.
    if cp_val >= cp_min:
        score += cp_weight

    app_sim = None
    if hog_store is not None and hog_weight > 0.0:
        f_a = hog_store.feature_for_row(early_sorted[-1])
        f_b = hog_store.feature_for_row(late_sorted[0])
        if f_a is not None and f_b is not None:
            app_sim = cosine_sim(f_a, f_b)
            if app_sim < app_sim_min and iou_val < 0.2 and dist_per_frame > 6.0:
                return -1.0, {"reason": "hog_mismatch", "app_sim": app_sim}
            app_bonus = (app_sim - app_sim_min) * 3.0
            score += hog_weight * app_bonus

    if n_overlap == 0 and gap <= 0 and iou_val >= 0.5:
        score += 2.0

    details = {
        "gap": gap, "iou": iou_val, "cp": cp_val, "dist": dist,
        "pred_dist": pred_dist, "w_ratio": w_ratio, "h_ratio": h_ratio,
        "dist_per_frame": dist_per_frame, "n_overlap": n_overlap,
        "app_sim": app_sim,
    }
    return score, details


def apply_merge_threshold(
    rows,
    threshold,
    max_gap=200,
    max_overlap=0,
    cp_min=0.7,
    cp_weight=0.8,
    n_iterations=4,
    hog_store: HOGFeatureStore | None = None,
    hog_weight=0.0,
    app_sim_min=0.3,
):
    for _ in range(n_iterations):
        tracks = build_tracks(rows)
        tids = sorted(tracks.keys())

        candidates = []
        for i, tid_a in enumerate(tids):
            for j, tid_b in enumerate(tids):
                if i >= j:
                    continue
                score, details = merge_score(
                    tracks[tid_a],
                    tracks[tid_b],
                    max_gap=max_gap,
                    max_overlap=max_overlap,
                    cp_min=cp_min,
                    cp_weight=cp_weight,
                    hog_store=hog_store,
                    hog_weight=hog_weight,
                    app_sim_min=app_sim_min,
                )
                if score >= threshold:
                    candidates.append((score, tid_a, tid_b, details))

        if not candidates:
            break
        candidates.sort(reverse=True)

        parent = {}

        def find(x):
            if x not in parent:
                parent[x] = x
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        merged_any = False
        for _, tid_a, tid_b, _ in candidates:
            ra, rb = find(tid_a), find(tid_b)
            if ra == rb:
                continue
            a_start = tracks[tid_a][0][0]
            b_start = tracks[tid_b][0][0]
            if a_start <= b_start:
                parent[rb] = ra
            else:
                parent[ra] = rb
            merged_any = True

        if not merged_any:
            break

        mapping = {}
        for tid in tids:
            root = find(tid)
            if root != tid:
                mapping[tid] = root

        new_rows = []
        for row in rows:
            new_tid = mapping.get(row[1], row[1])
            new_rows.append((row[0], new_tid) + row[2:])

        by_key = {}
        for row in new_rows:
            key = (row[0], row[1])
            if key not in by_key or row[6] > by_key[key][6]:
                by_key[key] = row
        rows = list(by_key.values())

    return rows


def eval_seq(pseudo_dir: Path, pred_rows, seq: str):
    gt_rows = load_mot(pseudo_dir / f"{seq}_thermal.txt")
    gt_by_frame = defaultdict(list)
    for r in gt_rows:
        gt_by_frame[r[0]].append(r)
    pred_by_frame = defaultdict(list)
    for r in pred_rows:
        pred_by_frame[r[0]].append(r)
    acc = mm.MOTAccumulator(auto_id=True)
    mf = max(max(gt_by_frame.keys() or [0]), max(pred_by_frame.keys() or [0]))
    for fr in range(1, mf + 1):
        g = gt_by_frame.get(fr, [])
        p = pred_by_frame.get(fr, [])
        dmat = mm.distances.iou_matrix(
            np.asarray([[r[2], r[3], r[4], r[5]] for r in g], dtype=float),
            np.asarray([[r[2], r[3], r[4], r[5]] for r in p], dtype=float),
            max_iou=0.5,
        )
        acc.update([r[1] for r in g], [r[1] for r in p], dmat)
    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "mota",
            "idf1",
            "num_switches",
            "num_false_positives",
            "num_misses",
            "precision",
            "recall",
        ],
    )
    return {m: float(summary.iloc[0][m]) for m in summary.columns}


def eval_all(pseudo_dir: Path, pred_by_seq, seqs):
    accs = []
    for seq in seqs:
        gt_rows = load_mot(pseudo_dir / f"{seq}_thermal.txt")
        gt_by_frame = defaultdict(list)
        for r in gt_rows:
            gt_by_frame[r[0]].append(r)
        pred_by_frame = defaultdict(list)
        for r in pred_by_seq[seq]:
            pred_by_frame[r[0]].append(r)
        acc = mm.MOTAccumulator(auto_id=True)
        mf = max(max(gt_by_frame.keys() or [0]), max(pred_by_frame.keys() or [0]))
        for fr in range(1, mf + 1):
            g = gt_by_frame.get(fr, [])
            p = pred_by_frame.get(fr, [])
            dmat = mm.distances.iou_matrix(
                np.asarray([[r[2], r[3], r[4], r[5]] for r in g], dtype=float),
                np.asarray([[r[2], r[3], r[4], r[5]] for r in p], dtype=float),
                max_iou=0.5,
            )
            acc.update([r[1] for r in g], [r[1] for r in p], dmat)
        accs.append(acc)
    mh = mm.metrics.create()
    return mh.compute_many(
        accs,
        metrics=[
            "mota",
            "idf1",
            "num_switches",
            "num_false_positives",
            "num_misses",
            "precision",
            "recall",
        ],
        names=seqs,
        generate_overall=True,
    )


def sample_combos(
    combos: list[tuple],
    max_evals: int,
    seed: int,
):
    if max_evals <= 0 or len(combos) <= max_evals:
        return combos
    rng = random.Random(seed)
    idx = list(range(len(combos)))
    rng.shuffle(idx)
    return [combos[i] for i in idx[:max_evals]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--pseudo-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--img-root", type=Path, default=Path("tmot_dataset_challenge/images/val"))
    parser.add_argument("--seqs", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-evals-per-seq", type=int, default=450)
    parser.add_argument("--n-iterations", type=int, default=4)

    parser.add_argument("--max-gap-grid", type=str, default="50,100,200")
    parser.add_argument("--max-overlap-grid", type=str, default="0,1,3")
    parser.add_argument("--cp-min-grid", type=str, default="0.5,0.7")
    parser.add_argument("--cp-weight-grid", type=str, default="0.0,0.8")
    parser.add_argument("--threshold-grid", type=str, default="0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,7.5")

    parser.add_argument("--use-hog-reid", action="store_true")
    parser.add_argument("--hog-min-area-grid", type=str, default="1200,1600,2500")
    parser.add_argument("--hog-weight-grid", type=str, default="0.5,1.0,1.5")
    parser.add_argument("--app-sim-min-grid", type=str, default="0.2,0.3,0.4")
    parser.add_argument("--hog-patch-size", type=int, default=64)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seqs = args.seqs or sorted(
        p.stem.replace("_thermal", "") for p in args.source_dir.glob("seq*_thermal.txt")
    )

    max_gap_grid = parse_int_grid(args.max_gap_grid)
    max_overlap_grid = parse_int_grid(args.max_overlap_grid)
    cp_min_grid = parse_float_grid(args.cp_min_grid)
    cp_weight_grid = parse_float_grid(args.cp_weight_grid)
    threshold_grid = parse_float_grid(args.threshold_grid)
    if args.use_hog_reid:
        hog_min_area_grid = parse_float_grid(args.hog_min_area_grid)
        hog_weight_grid = parse_float_grid(args.hog_weight_grid)
        app_sim_min_grid = parse_float_grid(args.app_sim_min_grid)
    else:
        hog_min_area_grid = [0.0]
        hog_weight_grid = [0.0]
        app_sim_min_grid = [0.0]

    all_combos = list(itertools.product(
        max_gap_grid,
        max_overlap_grid,
        cp_min_grid,
        cp_weight_grid,
        threshold_grid,
        hog_min_area_grid,
        hog_weight_grid,
        app_sim_min_grid,
    ))
    print(f"[info] total combos/seq={len(all_combos)}")

    best_per_seq = {}
    best_per_seq_params = {}

    for si, seq in enumerate(seqs):
        rows = load_mot(args.source_dir / f"{seq}_thermal.txt")
        baseline = eval_seq(args.pseudo_dir, rows, seq)
        best_idf1 = baseline["idf1"]
        best_rows = list(rows)
        best_params = {
            "threshold": None,
            "max_gap": None,
            "max_overlap": None,
            "cp_min": None,
            "cp_weight": None,
            "hog_min_area": None,
            "hog_weight": None,
            "app_sim_min": None,
            "idf1": best_idf1,
            "mota": baseline["mota"],
            "num_switches": baseline["num_switches"],
        }

        combos = sample_combos(all_combos, args.max_evals_per_seq, args.seed + si * 17)
        print(f"[{seq}] baseline idf1={baseline['idf1']:.6f}, evals={len(combos)}")

        hog_stores = {}

        for ci, combo in enumerate(combos, 1):
            (
                max_gap,
                max_overlap,
                cp_min,
                cp_weight,
                threshold,
                hog_min_area,
                hog_weight,
                app_sim_min,
            ) = combo
            hog_store = None
            if args.use_hog_reid and hog_weight > 0.0:
                area_key = float(hog_min_area)
                if area_key not in hog_stores:
                    hog_stores[area_key] = HOGFeatureStore(
                        img_root=args.img_root,
                        seq=seq,
                        min_area=area_key,
                        patch_size=args.hog_patch_size,
                    )
                hog_store = hog_stores[area_key]

            merged = apply_merge_threshold(
                list(rows),
                threshold=threshold,
                max_gap=max_gap,
                max_overlap=max_overlap,
                cp_min=cp_min,
                cp_weight=cp_weight,
                n_iterations=args.n_iterations,
                hog_store=hog_store,
                hog_weight=hog_weight,
                app_sim_min=app_sim_min,
            )
            m = eval_seq(args.pseudo_dir, merged, seq)

            if m["idf1"] > best_idf1 + 1e-9:
                best_idf1 = m["idf1"]
                best_rows = merged
                best_params = {
                    "threshold": float(threshold),
                    "max_gap": int(max_gap),
                    "max_overlap": int(max_overlap),
                    "cp_min": float(cp_min),
                    "cp_weight": float(cp_weight),
                    "hog_min_area": float(hog_min_area),
                    "hog_weight": float(hog_weight),
                    "app_sim_min": float(app_sim_min),
                    "idf1": float(m["idf1"]),
                    "mota": float(m["mota"]),
                    "num_switches": float(m["num_switches"]),
                    "precision": float(m["precision"]),
                    "recall": float(m["recall"]),
                }
                print(
                    f"  [best] {ci}/{len(combos)} idf1={m['idf1']:.6f} mota={m['mota']:.6f} "
                    f"sw={m['num_switches']:.0f} params={best_params}"
                )

        best_per_seq[seq] = best_rows
        best_per_seq_params[seq] = best_params
        print(
            f"[{seq}] done baseline={baseline['idf1']:.6f} -> best={best_idf1:.6f} "
            f"delta={best_idf1 - baseline['idf1']:+.6f}"
        )

    summary = eval_all(args.pseudo_dir, best_per_seq, seqs)
    overall = summary.loc["OVERALL"]
    print(
        f"\n[OVERALL] IDF1={float(overall['idf1']):.6f} MOTA={float(overall['mota']):.6f} "
        f"sw={float(overall['num_switches']):.0f} fp={float(overall['num_false_positives']):.0f} "
        f"miss={float(overall['num_misses']):.0f}"
    )
    print("\nPer-sequence:")
    for seq in seqs:
        r = summary.loc[seq]
        print(
            f"  {seq}: IDF1={float(r['idf1']):.4f} MOTA={float(r['mota']):.4f} "
            f"sw={float(r['num_switches']):.0f} fp={float(r['num_false_positives']):.0f} "
            f"miss={float(r['num_misses']):.0f}"
        )

    for seq in seqs:
        save_mot(args.out_dir / f"{seq}_thermal.txt", best_per_seq[seq])

    payload = {
        "per_seq": best_per_seq_params,
        "overall": {
            "idf1": float(overall["idf1"]),
            "mota": float(overall["mota"]),
            "num_switches": float(overall["num_switches"]),
            "num_false_positives": float(overall["num_false_positives"]),
            "num_misses": float(overall["num_misses"]),
            "precision": float(overall["precision"]),
            "recall": float(overall["recall"]),
        },
        "config": {
            "source_dir": str(args.source_dir),
            "pseudo_dir": str(args.pseudo_dir),
            "use_hog_reid": bool(args.use_hog_reid),
            "max_evals_per_seq": int(args.max_evals_per_seq),
            "n_iterations": int(args.n_iterations),
            "seed": int(args.seed),
            "max_gap_grid": max_gap_grid,
            "max_overlap_grid": max_overlap_grid,
            "cp_min_grid": cp_min_grid,
            "cp_weight_grid": cp_weight_grid,
            "threshold_grid": threshold_grid,
            "hog_min_area_grid": hog_min_area_grid,
            "hog_weight_grid": hog_weight_grid,
            "app_sim_min_grid": app_sim_min_grid,
        },
    }
    (args.out_dir / "params.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
