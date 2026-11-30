#!/usr/bin/env python3
"""Convert Barros et al. Seismic_D SEG-Y archives into a shot-gather-grouped NPZ patch archive.

Reads the clean Seismic_D SEG-Y file (420 Marmousi shot gathers x 600 traces x 2501 samples)
alongside multiple real swell-noise SEG-Y files (e.g. Noisy_1_1, Noisy_1_5, Noisy_2_2, Noisy_2_10),
extracts non-overlapping 128x128 patches per shot gather, balances noise conditions across patches,
and writes a single uncompressed `.npz` archive with strict `group_ids` (`shot_000`..`shot_419`)
compatible with `SwellNoiseBenchmarkDataset` for zero-leakage train/val/test splitting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import segyio


def extract_paired_patches(
    clean_sec: np.ndarray,
    noisy_sec: np.ndarray,
    window_size: int = 128,
    stride: int = 128,
    min_std: float = 1e-6,
) -> list[tuple[np.ndarray, np.ndarray]]:
    h, w = clean_sec.shape
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for y in range(0, h - window_size + 1, stride):
        for x in range(0, w - window_size + 1, stride):
            c_patch = clean_sec[y : y + window_size, x : x + window_size]
            n_patch = noisy_sec[y : y + window_size, x : x + window_size]
            if not (np.isfinite(c_patch).all() and np.isfinite(n_patch).all()):
                continue
            if float(np.std(c_patch)) < min_std:
                continue
            pairs.append((c_patch.astype(np.float32), n_patch.astype(np.float32)))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free patch NPZ from Barros et al. Seismic_D SEG-Ys.")
    parser.add_argument("--clean-segy", type=str, required=True)
    parser.add_argument("--noisy-segys", type=str, nargs="+", required=True)
    parser.add_argument("--output-npz", type=str, required=True)
    parser.add_argument("--traces-per-shot", type=int, default=600)
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--min-std", type=float, default=1e-6)
    args = parser.parse_args()

    clean_path = Path(args.clean_segy)
    noisy_paths = [Path(p) for p in args.noisy_segys]
    out_path = Path(args.output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clean_f = segyio.open(str(clean_path), "r", ignore_geometry=True)
    noisy_fs = [segyio.open(str(p), "r", ignore_geometry=True) for p in noisy_paths]
    noisy_labels = [p.stem for p in noisy_paths]

    try:
        n_traces = clean_f.tracecount
        n_samples = len(clean_f.samples)
        dt_us = clean_f.bin[segyio.BinField.Interval]
        for nf, npth in zip(noisy_fs, noisy_paths):
            if nf.tracecount != n_traces or len(nf.samples) != n_samples:
                raise ValueError(
                    f"Shape mismatch for {npth}: ({nf.tracecount}, {len(nf.samples)}) vs ({n_traces}, {n_samples})"
                )

        n_shots = n_traces // args.traces_per_shot
        print(
            f"Loaded clean={clean_path.name} ({n_traces} traces, {n_samples} samples, dt={dt_us} us) "
            f"| {n_shots} shots x {args.traces_per_shot} traces | {len(noisy_fs)} noisy variants"
        )

        clean_patches: list[np.ndarray] = []
        noisy_patches: list[np.ndarray] = []
        group_ids: list[str] = []
        noise_tags: list[str] = []

        k = len(noisy_fs)
        patch_counter = 0
        for s in range(n_shots):
            t0 = s * args.traces_per_shot
            t1 = t0 + args.traces_per_shot
            # Read clean shot gather: shape (n_samples, traces_per_shot)
            clean_sec = np.asarray(clean_f.trace.raw[t0:t1], dtype=np.float32).T
            # Read all noisy variants for this shot gather once
            noisy_secs = [np.asarray(nf.trace.raw[t0:t1], dtype=np.float32).T for nf in noisy_fs]

            # Extract valid patch coordinates using clean_sec, then pair each patch with a balanced noisy variant
            h, w = clean_sec.shape
            gid = f"shot_{s:03d}"
            for y in range(0, h - args.window_size + 1, args.stride):
                for x in range(0, w - args.window_size + 1, args.stride):
                    c_patch = clean_sec[y : y + args.window_size, x : x + args.window_size]
                    if not np.isfinite(c_patch).all() or float(np.std(c_patch)) < args.min_std:
                        continue
                    v_idx = (patch_counter + s) % k
                    n_patch = noisy_secs[v_idx][y : y + args.window_size, x : x + args.window_size]
                    if not np.isfinite(n_patch).all():
                        continue
                    clean_patches.append(c_patch.copy())
                    noisy_patches.append(n_patch.copy())
                    group_ids.append(gid)
                    noise_tags.append(noisy_labels[v_idx])
                    patch_counter += 1

            if (s + 1) % 50 == 0 or s == n_shots - 1:
                print(f"  Processed shot {s + 1}/{n_shots} | total patches={len(clean_patches)}")

        clean_arr = np.stack(clean_patches, axis=0).astype(np.float32)
        noisy_arr = np.stack(noisy_patches, axis=0).astype(np.float32)
        gid_arr = np.asarray(group_ids)
        tag_arr = np.asarray(noise_tags)

        np.savez(
            out_path,
            clean=clean_arr,
            noisy=noisy_arr,
            group_ids=gid_arr,
            noise_tags=tag_arr,
        )
        print(
            f"Saved {out_path} | clean={clean_arr.shape} noisy={noisy_arr.shape} "
            f"| unique shots={len(set(group_ids))} | size={out_path.stat().st_size / (1024**3):.2f} GB"
        )
    finally:
        clean_f.close()
        for nf in noisy_fs:
            nf.close()


if __name__ == "__main__":
    main()
