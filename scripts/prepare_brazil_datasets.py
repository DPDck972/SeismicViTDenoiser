#!/usr/bin/env python3
"""Helper CLI to download, organize, and inspect Brazilian public seismic datasets.

Supported datasets:
1. ``barros-swell``: Petrobras / COPPE-UFRJ Real Swell Noise Benchmark (Barros et al.)
   hosted on Harvard Dataverse (DOI: 10.7910/DVN/EXOCYD).
2. ``reate-guide``: Interactive instructions and directory setup for Brazilian onshore
   SEG-Y datasets from REATE / ANP-CPRM (Potiguar, Recôncavo, Tacutu, Sergipe-Alagoas, etc.).
3. ``inspect-segy``: Inspect trace count, sample interval (dt), 3D inline geometry, and
   amplitude statistics of any downloaded SEG-Y file before running evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

BARROS_DOI = "doi:10.7910/DVN/EXOCYD"
DATAVERSE_API = "https://dataverse.harvard.edu/api"


def build_dataverse_metadata_url(persistent_id: str = BARROS_DOI) -> str:
    """Return the Harvard Dataverse API endpoint listing files for ``persistent_id``."""
    query = urlencode({"persistentId": persistent_id})
    return f"{DATAVERSE_API}/datasets/:persistentId/?{query}"


def parse_dataverse_files(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract file metadata entries (id, filename, size, download_url) from Dataverse JSON."""
    files = payload.get("data", {}).get("latestVersion", {}).get("files", [])
    entries: list[dict[str, Any]] = []
    for item in files:
        df = item.get("dataFile", {})
        file_id = df.get("id")
        filename = df.get("filename")
        if file_id is None or not filename:
            continue
        entries.append(
            {
                "id": file_id,
                "filename": filename,
                "directory_label": item.get("directoryLabel", ""),
                "filesize": int(df.get("filesize", 0)),
                "download_url": f"{DATAVERSE_API}/access/datafile/{file_id}",
            }
        )
    return entries


def download_barros_swell(output_dir: Path, list_only: bool = False, max_files: int | None = None) -> None:
    """Query Harvard Dataverse DOI 10.7910/DVN/EXOCYD and optionally download files."""
    url = build_dataverse_metadata_url(BARROS_DOI)
    print(f"Querying Harvard Dataverse ({BARROS_DOI}): {url}")
    with urlopen(url, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    entries = parse_dataverse_files(payload)
    if not entries:
        print("No files returned from Dataverse API. Visit https://doi.org/10.7910/DVN/EXOCYD directly.")
        return

    print(f"Found {len(entries)} file(s) in Barros et al. Swell Noise Benchmark:")
    for idx, entry in enumerate(entries, start=1):
        size_mb = entry["filesize"] / (1024.0 * 1024.0)
        rel = f"{entry['directory_label']}/{entry['filename']}" if entry["directory_label"] else entry["filename"]
        print(f"  [{idx:02d}] {rel} ({size_mb:.2f} MB) -> {entry['download_url']}")

    if list_only:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    to_fetch = entries[:max_files] if max_files is not None else entries
    for entry in to_fetch:
        sub = output_dir / entry["directory_label"] if entry["directory_label"] else output_dir
        sub.mkdir(parents=True, exist_ok=True)
        dest = sub / entry["filename"]
        if dest.exists() and dest.stat().st_size == entry["filesize"]:
            print(f"Skipping existing file: {dest}")
            continue
        print(f"Downloading {entry['filename']} -> {dest} ...")
        with urlopen(entry["download_url"], timeout=300) as resp, dest.open("wb") as handle:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    print(f"Download complete under {output_dir}.")


def setup_reate_directory(output_dir: Path) -> None:
    """Create the local folder structure and print step-by-step REATE / ANP download guide."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"""
=== Brazilian Onshore Real Field Seismic Data (REATE / ANP-CPRM) ===
Created target directory: {output_dir}

1. Visit the official free open-data portal:
     https://reate.cprm.gov.br/anp/
2. Select a Brazilian onshore basin (recommended: Bacia Potiguar, Recôncavo,
   Sergipe-Alagoas, Tucano, Parnaíba, or Tacutu).
3. Download one or more post-stack 2D or 3D SEG-Y (.sgy / .segy) surveys
   and place them inside:
     {output_dir}
   (Tip: download individual surveys rather than full basin archives, which can exceed 100 GB.)
4. Inspect any downloaded file before running inference:
     python3 scripts/prepare_brazil_datasets.py --dataset inspect-segy --path {output_dir}/<file>.sgy
5. Run zero-shot evaluation with SeismicViTDenoiser:
     python3 -m evaluation.evaluate \\
       --config configs/eval_reate_potiguar.yaml \\
       --checkpoint runs/vit_p8_adaln/best.pt \\
       --scenario-name potiguar_zero_shot \\
       --output-dir runs/potiguar_eval

For Brazilian OFFSHORE basins (Campos, Santos, Potiguar-Mar, Jequitinhonha):
  - Browse survey polygons at https://geomaps.anp.gov.br/
  - Request free academic FTP access (Res. ANP 889/2022) via helpdesk@anp.gov.br
"""
    )


def inspect_segy(path: Path) -> None:
    """Print geometry, sample interval, and amplitude statistics for a SEG-Y file or directory."""
    try:
        import numpy as np
        import segyio
    except ImportError as exc:
        raise ImportError("Install `segyio` (`pip install segyio`) to inspect SEG-Y files.") from exc

    if not path.exists():
        raise FileNotFoundError(f"SEG-Y path not found: {path}")

    if path.is_dir():
        files = sorted(
            p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".sgy", ".segy"}
        )
        print(f"Found {len(files)} SEG-Y file(s) recursively under {path}:")
        for sfile in files[:20]:
            inspect_segy(sfile)
        if len(files) > 20:
            print(f"  ... ({len(files) - 20} additional SEG-Y files omitted)")
        return

    print(f"Inspecting SEG-Y file: {path}")
    try:
        with segyio.open(str(path), "r", ignore_geometry=False) as f:
            dt_us = f.bin[segyio.BinField.Interval]
            print(f"  Geometry: 3D (inlines={len(f.ilines)}, crosslines={len(f.xlines)})")
            print(f"  Samples/trace: {len(f.samples)} | dt: {dt_us / 1e6:.4f} s ({dt_us} us)")
            sample_slice = np.asarray(f.iline[f.ilines[0]], dtype=np.float32)
            print(
                f"  First inline shape (xl, nt): {sample_slice.shape} | "
                f"min={sample_slice.min():.4g}, max={sample_slice.max():.4g}, std={sample_slice.std():.4g}"
            )
            return
    except (RuntimeError, ValueError):
        pass

    with segyio.open(str(path), "r", ignore_geometry=True) as f:
        dt_us = f.bin[segyio.BinField.Interval]
        n_traces = f.tracecount
        sample_traces = np.stack(
            [np.asarray(f.trace[i], dtype=np.float32) for i in range(min(n_traces, 512))],
            axis=1,
        )
        print(f"  Geometry: 2D / unstructured ({n_traces} traces)")
        print(f"  Samples/trace: {len(f.samples)} | dt: {dt_us / 1e6:.4f} s ({dt_us} us)")
        print(
            f"  Sample block stats: min={sample_traces.min():.4g}, "
            f"max={sample_traces.max():.4g}, std={sample_traces.std():.4g}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and inspect Brazilian public seismic datasets.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["barros-swell", "reate-guide", "inspect-segy"],
        help="Action to perform.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination folder for downloads or REATE setup.",
    )
    parser.add_argument("--path", type=str, default=None, help="Path to a .sgy/.segy file for inspect-segy.")
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="List files available in Harvard Dataverse without downloading.",
    )
    parser.add_argument("--max-files", type=int, default=None, help="Optional cap on number of files to download.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset == "barros-swell":
        out = Path(args.output_dir or "data/raw/barros_swell_noise")
        download_barros_swell(out, list_only=args.list_only, max_files=args.max_files)
    elif args.dataset == "reate-guide":
        out = Path(args.output_dir or "data/raw/reate_potiguar")
        setup_reate_directory(out)
    elif args.dataset == "inspect-segy":
        if not args.path:
            raise ValueError("--path is required when using --dataset inspect-segy")
        inspect_segy(Path(args.path))


if __name__ == "__main__":
    main()
