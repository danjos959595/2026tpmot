#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# The bundled released method imports motmetrics for tuning/evaluation helpers.
# Exact submission reproduction only needs the merge and MOT I/O functions.
if "motmetrics" not in sys.modules:
    sys.modules["motmetrics"] = types.SimpleNamespace()

from method.targeted_fix_v3_fasttracker import apply_merge_threshold, load_mot, save_mot


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce the exact released TP-MOT submission from saved params.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--expected-dir", type=Path, default=None)
    parser.add_argument("--zip-path", type=Path, default=None)
    return parser.parse_args()


def build_submission(source_dir: Path, params_path: Path, out_dir: Path) -> list[str]:
    payload = json.loads(params_path.read_text(encoding="utf-8"))
    per_seq = payload["per_seq"]
    n_iterations = int(payload["config"].get("n_iterations", 4))

    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = sorted(p.stem.replace("_thermal", "") for p in source_dir.glob("seq*_thermal.txt"))
    for seq in seqs:
        rows = load_mot(source_dir / f"{seq}_thermal.txt")
        cfg = per_seq[seq]
        if cfg["threshold"] is None:
            merged = rows
        else:
            merged = apply_merge_threshold(
                list(rows),
                threshold=float(cfg["threshold"]),
                max_gap=int(cfg["max_gap"]),
                max_overlap=int(cfg["max_overlap"]),
                cp_min=float(cfg["cp_min"]),
                cp_weight=float(cfg["cp_weight"]),
                n_iterations=n_iterations,
                hog_store=None,
                hog_weight=0.0,
                app_sim_min=0.0,
            )
        save_mot(out_dir / f"{seq}_thermal.txt", merged)
    return seqs


def verify_hashes(out_dir: Path, expected_dir: Path, seqs: list[str]) -> bool:
    ok = True
    for seq in seqs:
        out_path = out_dir / f"{seq}_thermal.txt"
        expected_path = expected_dir / f"{seq}_thermal.txt"
        out_hash = md5sum(out_path)
        expected_hash = md5sum(expected_path)
        matched = out_hash == expected_hash
        status = "MATCH" if matched else "MISMATCH"
        print(f"{seq}: {status} {out_hash}")
        if not matched:
            ok = False
    return ok


def write_zip(out_dir: Path, zip_path: Path, seqs: list[str]) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for seq in seqs:
            txt_path = out_dir / f"{seq}_thermal.txt"
            zf.write(txt_path, arcname=txt_path.name)
    print(f"wrote zip: {zip_path}")


def main() -> int:
    args = parse_args()
    seqs = build_submission(args.source_dir, args.params, args.out_dir)

    if args.expected_dir is not None:
        ok = verify_hashes(args.out_dir, args.expected_dir, seqs)
        if not ok:
            print("verification failed")
            return 1

    if args.zip_path is not None:
        write_zip(args.out_dir, args.zip_path, seqs)

    print("reproduction complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
