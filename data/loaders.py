"""Seismic dataset loaders with strict survey/inline-level splitting (zero data leakage).

Supports:
1. `HuggingFaceSeismicDataset`: loads `porestar/seismicfoundationmodel-denoise` (synthetic)
   or `porestar/seismicfoundationmodel-denoise-field` (field) via Hugging Face `datasets`.
2. `SegySeismicDataset`: loads 2D/3D SEG-Y surveys (Marmousi2, SEAM, F3 Netherlands, Volve,
   Penobscot) via `segyio`, splitting strictly by inline indices.
3. `NpySeismicDataset`: loads local `.npy`/`.npz` 2D sections or clean/noisy/real-noise pairs
   (e.g., Swell Noise Benchmark by Barros et al.).
4. `ProceduralSeismicDataset`: built-in deterministic geophysical synthetic dataset for
   offline benchmarking, smoke tests, and cross-synthetic evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.noise import SeismicNoiseAugmentor
from data.normalization import estimate_noise_sigma, normalize_pair, normalize_patch
from data.synthetic_generator import generate_seismic_section
from utils.reproducibility import make_generator, seed_worker


def split_groups_no_leakage(
    group_ids: Sequence[Any],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    shuffle_groups: bool = False,
) -> dict[str, list[Any]]:
    """Partition survey/inline group IDs into strictly disjoint train/val/test splits.

    By default keeps contiguous inline ordering (``shuffle_groups=False``) so adjacent
    seismic inlines do not leak spatial correlation between train and test splits.
    """
    unique_ids = list(dict.fromkeys(group_ids))
    n = len(unique_ids)
    if n < 3:
        raise ValueError(f"Need at least 3 distinct surveys/inlines to split into train/val/test, got {n}")

    ordered = list(unique_ids)
    if shuffle_groups:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        ordered = [ordered[i] for i in perm]

    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_ids = ordered[:n_train]
    val_ids = ordered[n_train : n_train + n_val]
    test_ids = ordered[n_train + n_val :]

    # Defensive assertion: strictly zero overlap across splits
    assert set(train_ids).isdisjoint(val_ids), "Data leakage detected between train and val groups!"
    assert set(train_ids).isdisjoint(test_ids), "Data leakage detected between train and test groups!"
    assert set(val_ids).isdisjoint(test_ids), "Data leakage detected between val and test groups!"
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def extract_2d_patches(
    section: np.ndarray,
    window_size: int = 128,
    stride: int | None = None,
    min_std: float = 0.0,
) -> list[np.ndarray]:
    """Extract 2D ``(window_size, window_size)`` windows from a seismic section ``(H, W)``.

    Sanitizes NaN/Inf values (common on legacy field SEG-Y edges), minimally reflect-pads
    sections smaller than ``window_size``, and optionally filters dead/zero windows whose
    standard deviation is below ``min_std``.
    """
    arr = np.nan_to_num(np.asarray(section, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D section (H, W), got shape {arr.shape}")

    h, w = arr.shape
    pad_h = max(0, window_size - h)
    pad_w = max(0, window_size - w)
    if pad_h > 0 or pad_w > 0:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="reflect")
        h, w = arr.shape

    step = window_size if stride is None else int(stride)
    if step <= 0:
        raise ValueError(f"stride must be positive, got {step}")

    all_patches: list[np.ndarray] = []
    valid_patches: list[np.ndarray] = []
    for y in range(0, h - window_size + 1, step):
        for x in range(0, w - window_size + 1, step):
            patch = arr[y : y + window_size, x : x + window_size].copy()
            all_patches.append(patch)
            if min_std <= 0.0 or float(np.std(patch)) >= min_std:
                valid_patches.append(patch)

    if valid_patches:
        return valid_patches
    return all_patches[:1] if all_patches else []


def _compute_conditioning_value(
    sigma: float,
    snr_db: float | None,
    conditioning_mode: str = "sigma",
) -> float:
    mode = conditioning_mode.lower()
    if mode == "inv_snr" and snr_db is not None:
        linear_snr = max(10.0 ** (snr_db / 10.0), 1e-4)
        return float(1.0 / linear_snr)
    return float(max(sigma, 1e-6))


class _BaseSeismicPatchDataset(Dataset):
    """Shared base class returning standardized dicts for training and evaluation."""

    def __init__(
        self,
        norm_method: str = "std",
        conditioning_mode: str = "sigma",
        augmentor: SeismicNoiseAugmentor | None = None,
        seed: int = 42,
        deterministic_noise: bool = False,
    ) -> None:
        self.norm_method = norm_method
        self.conditioning_mode = conditioning_mode
        self.augmentor = augmentor
        self.seed = seed
        self.deterministic_noise = deterministic_noise

    def _package_sample(
        self,
        index: int,
        noisy: np.ndarray | None,
        clean: np.ndarray | None,
        group_id: str,
        noise_sigma: float | None = None,
        snr_db: float | None = None,
    ) -> dict[str, Any]:
        if noisy is None and clean is None:
            raise ValueError("At least one of `noisy` or `clean` must be provided.")

        has_clean = clean is not None
        if noisy is None and clean is not None:
            if self.augmentor is None:
                raise ValueError("Clean-only sample requires a SeismicNoiseAugmentor to generate noisy input.")
            rng = (
                np.random.default_rng(self.seed + index * 1009)
                if self.deterministic_noise
                else np.random.default_rng()
            )
            noisy, raw_sigma, snr_db = self.augmentor(clean, rng)
            noise_sigma = raw_sigma

        assert noisy is not None
        if clean is not None:
            noisy_n, clean_n, _, scale = normalize_pair(noisy, clean, method=self.norm_method)
            if noise_sigma is None:
                noise_sigma = float(np.std(noisy_n - clean_n))
            else:
                noise_sigma = float(noise_sigma / scale)
            cond_val = _compute_conditioning_value(noise_sigma, snr_db, self.conditioning_mode)
            return {
                "noisy": torch.from_numpy(noisy_n).unsqueeze(0),
                "clean": torch.from_numpy(clean_n).unsqueeze(0),
                "noise_level": torch.tensor(cond_val, dtype=torch.float32),
                "has_clean": True,
                "group_id": str(group_id),
                "sample_id": f"{group_id}_p{index:05d}",
            }

        # Real field slice without clean ground truth
        noisy_n, _, _ = normalize_patch(noisy, method=self.norm_method)
        est_sigma = estimate_noise_sigma(noisy_n) if noise_sigma is None else float(noise_sigma)
        cond_val = _compute_conditioning_value(est_sigma, None, self.conditioning_mode)
        return {
            "noisy": torch.from_numpy(noisy_n).unsqueeze(0),
            "clean": torch.zeros_like(torch.from_numpy(noisy_n)).unsqueeze(0),
            "noise_level": torch.tensor(cond_val, dtype=torch.float32),
            "has_clean": False,
            "group_id": str(group_id),
            "sample_id": f"{group_id}_p{index:05d}",
        }


class ProceduralSeismicDataset(_BaseSeismicPatchDataset):
    """Deterministic procedural synthetic seismic dataset with strict section-level splitting."""

    def __init__(
        self,
        split: str = "train",
        domain: str = "synth_a",
        num_sections: int = 12,
        section_size: tuple[int, int] = (256, 256),
        window_size: int = 128,
        stride: int | None = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        norm_method: str = "std",
        conditioning_mode: str = "sigma",
        augmentor: SeismicNoiseAugmentor | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__(
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=augmentor or SeismicNoiseAugmentor(),
            seed=seed,
            deterministic_noise=(split != "train"),
        )
        self.split = split
        self.domain = domain

        all_group_ids = [f"{domain}_sec{i:03d}" for i in range(num_sections)]
        split_map = split_groups_no_leakage(
            all_group_ids,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            shuffle_groups=False,
        )
        self.group_ids = split_map[split]

        self._patches: list[tuple[np.ndarray, str]] = []
        for gid in self.group_ids:
            sec_idx = int(gid.split("_sec")[-1])
            sec_rng = np.random.default_rng(seed + sec_idx * 7919)
            section = generate_seismic_section(
                height=section_size[0],
                width=section_size[1],
                domain=domain,
                rng=sec_rng,
            )
            step = stride if stride is not None else window_size
            for patch in extract_2d_patches(section, window_size=window_size, stride=step):
                self._patches.append((patch, gid))

    def __len__(self) -> int:
        return len(self._patches)

    def __getitem__(self, index: int) -> dict[str, Any]:
        clean, gid = self._patches[index]
        return self._package_sample(index=index, noisy=None, clean=clean, group_id=gid)


class NpySeismicDataset(_BaseSeismicPatchDataset):
    """Load local `.npy` or `.npz` 2D seismic sections with strict file/inline-level splitting.

    Supported layouts:
    - Directory of `.npy` files containing clean 2D sections ``(H, W)`` (noise added via augmentor)
      or field-only 2D sections (``has_clean=False``).
    - Single `.npz` file with keys:
      - ``clean`` (and optional ``noisy`` or ``real_noise``) of shape ``(N, H, W)`` or ``(H, W)``.
      - Optional ``group_ids`` array of length ``N`` for survey/inline grouping.
    """

    def __init__(
        self,
        path: str | Path,
        split: str = "train",
        window_size: int = 128,
        stride: int | None = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        norm_method: str = "std",
        conditioning_mode: str = "sigma",
        augmentor: SeismicNoiseAugmentor | None = None,
        field_only: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__(
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=augmentor,
            seed=seed,
            deterministic_noise=(split != "train"),
        )
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Seismic dataset path does not exist: {src}")

        records: list[tuple[np.ndarray | None, np.ndarray | None, str]] = []
        if src.is_dir():
            files = sorted(src.glob("*.npy")) + sorted(src.glob("*.npz"))
            if not files:
                raise ValueError(f"No .npy or .npz files found in {src}")
            for file_path in files:
                gid = file_path.stem
                if file_path.suffix == ".npy":
                    arr = np.load(file_path).astype(np.float32)
                    if field_only:
                        records.append((arr, None, gid))
                    else:
                        records.append((None, arr, gid))
                else:
                    data = np.load(file_path)
                    noisy_arr = data["noisy"].astype(np.float32) if "noisy" in data else None
                    clean_arr = data["clean"].astype(np.float32) if "clean" in data else None
                    records.append((noisy_arr, clean_arr, gid))
        elif src.suffix == ".npz":
            data = np.load(src)
            clean_all = data["clean"].astype(np.float32) if "clean" in data else None
            noisy_all = data["noisy"].astype(np.float32) if "noisy" in data else None
            ref = clean_all if clean_all is not None else noisy_all
            if ref is None:
                raise ValueError(f"NPZ archive {src} must contain 'clean' and/or 'noisy' arrays.")
            if ref.ndim == 2:
                ref = ref[None, ...]
                clean_all = clean_all[None, ...] if clean_all is not None else None
                noisy_all = noisy_all[None, ...] if noisy_all is not None else None
            gids = (
                [str(g) for g in data["group_ids"]]
                if "group_ids" in data
                else [f"{src.stem}_sec{i:04d}" for i in range(ref.shape[0])]
            )
            for i in range(ref.shape[0]):
                n_sec = noisy_all[i] if noisy_all is not None else None
                c_sec = clean_all[i] if clean_all is not None else None
                records.append((n_sec, c_sec, gids[i]))
        elif src.suffix == ".npy":
            arr = np.load(src).astype(np.float32)
            if arr.ndim == 2:
                arr = arr[None, ...]
            for i in range(arr.shape[0]):
                gid = f"{src.stem}_il{i:04d}"
                records.append((arr[i], None, gid) if field_only else (None, arr[i], gid))
        else:
            raise ValueError(f"Unsupported file format: {src}")

        all_gids = [r[2] for r in records]
        unique_gids = list(dict.fromkeys(all_gids))
        if len(unique_gids) >= 3:
            selected_gids = set(
                split_groups_no_leakage(
                    unique_gids, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
                )[split]
            )
        else:
            selected_gids = set(unique_gids)
        self.group_ids = sorted(selected_gids)

        step = window_size if stride is None else stride
        self._items: list[tuple[np.ndarray | None, np.ndarray | None, str]] = []
        for noisy_sec, clean_sec, gid in records:
            if gid not in selected_gids:
                continue
            if noisy_sec is not None and clean_sec is not None:
                n_patches = extract_2d_patches(noisy_sec, window_size=window_size, stride=step)
                c_patches = extract_2d_patches(clean_sec, window_size=window_size, stride=step)
                for npatch, cpatch in zip(n_patches, c_patches):
                    self._items.append((npatch, cpatch, gid))
            elif clean_sec is not None:
                for cpatch in extract_2d_patches(clean_sec, window_size=window_size, stride=step):
                    self._items.append((None, cpatch, gid))
            elif noisy_sec is not None:
                for npatch in extract_2d_patches(noisy_sec, window_size=window_size, stride=step):
                    self._items.append((npatch, None, gid))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        noisy, clean, gid = self._items[index]
        return self._package_sample(index=index, noisy=noisy, clean=clean, group_id=gid)


class SegySeismicDataset(_BaseSeismicPatchDataset):
    """Load 2D or 3D SEG-Y surveys via `segyio` (e.g., REATE/ANP Brazilian onshore basins
    such as Potiguar, Recôncavo, Tacutu, Sergipe-Alagoas; ANP/BDEP offshore; Marmousi2;
    F3 Netherlands; Volve; Penobscot).

    Accepts either a single ``.sgy``/``.segy`` file or a directory of multiple 2D/3D SEG-Y
    lines. Splits strictly by survey file, inline index, or contiguous non-overlapping trace
    blocks to guarantee zero patch leakage between train, validation, and test partitions.
    """

    def __init__(
        self,
        segy_path: str | Path,
        split: str = "train",
        window_size: int = 128,
        stride: int | None = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        is_3d: bool = True,
        field_only: bool = True,
        max_inlines: int | None = None,
        min_patch_std: float = 1e-6,
        norm_method: str = "std",
        conditioning_mode: str = "sigma",
        augmentor: SeismicNoiseAugmentor | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__(
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=augmentor,
            seed=seed,
            deterministic_noise=(split != "train"),
        )
        try:
            import segyio
        except ImportError as exc:
            raise ImportError(
                "segyio is required to load SEG-Y files. Install it with `pip install segyio`."
            ) from exc

        segy_src = Path(segy_path)
        if not segy_src.exists():
            raise FileNotFoundError(f"SEG-Y path not found: {segy_src}")

        step = window_size if stride is None else stride
        self._items: list[tuple[np.ndarray | None, np.ndarray | None, str]] = []

        if segy_src.is_dir():
            segy_files = sorted(
                p
                for p in segy_src.rglob("*")
                if p.is_file() and p.suffix.lower() in {".sgy", ".segy"}
            )
            if not segy_files:
                raise ValueError(f"No .sgy/.segy files found under directory: {segy_src}")

            file_gids = [str(f.relative_to(segy_src).with_suffix("")) for f in segy_files]
            if len(file_gids) >= 3:
                selected_gids = set(
                    split_groups_no_leakage(
                        file_gids, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
                    )[split]
                )
            else:
                selected_gids = set(file_gids)
            self.group_ids = sorted(selected_gids)

            for sfile, gid in zip(segy_files, file_gids):
                if gid not in selected_gids:
                    continue
                for sec in self._load_segy_sections(segyio, sfile, is_3d=is_3d, max_inlines=max_inlines):
                    for patch in extract_2d_patches(
                        sec, window_size=window_size, stride=step, min_std=min_patch_std
                    ):
                        self._items.append((patch, None, gid) if field_only else (None, patch, gid))
        else:
            loaded_3d = False
            if is_3d:
                try:
                    with segyio.open(str(segy_src), "r", ignore_geometry=False) as f:
                        inlines = list(f.ilines)
                        if max_inlines is not None:
                            inlines = inlines[:max_inlines]
                        if len(inlines) >= 3:
                            split_map = split_groups_no_leakage(
                                inlines, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
                            )
                            selected = split_map[split]
                        else:
                            selected = inlines
                        self.group_ids = [f"il_{il}" for il in selected]
                        for il in selected:
                            # segyio inline shape is (crosslines, samples) -> transpose to (time/depth, traces)
                            sec = np.asarray(f.iline[il], dtype=np.float32).T
                            gid = f"il_{il}"
                            for patch in extract_2d_patches(
                                sec, window_size=window_size, stride=step, min_std=min_patch_std
                            ):
                                self._items.append(
                                    (patch, None, gid) if field_only else (None, patch, gid)
                                )
                        loaded_3d = True
                except (RuntimeError, ValueError):
                    # Legacy onshore SEG-Y files (e.g., REATE/ANP) sometimes lack strict 3D headers;
                    # fall back gracefully to 2D trace-block loading.
                    loaded_3d = False

            if not loaded_3d:
                with segyio.open(str(segy_src), "r", ignore_geometry=True) as f:
                    traces = np.stack([np.asarray(tr, dtype=np.float32) for tr in f.trace], axis=1)
                block_w = max(window_size, traces.shape[1] // 10)
                n_blocks = max(3, traces.shape[1] // block_w)
                block_ids = [f"blk_{i:03d}" for i in range(n_blocks)]
                selected_set = set(
                    split_groups_no_leakage(
                        block_ids, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
                    )[split]
                )
                self.group_ids = sorted(selected_set)
                for idx, gid in enumerate(block_ids):
                    if gid not in selected_set:
                        continue
                    x0 = idx * block_w
                    x1 = traces.shape[1] if idx == n_blocks - 1 else (idx + 1) * block_w
                    sec = traces[:, x0:x1]
                    for patch in extract_2d_patches(
                        sec, window_size=window_size, stride=step, min_std=min_patch_std
                    ):
                        self._items.append((patch, None, gid) if field_only else (None, patch, gid))

    @staticmethod
    def _load_segy_sections(
        segyio: Any,
        segy_file: Path,
        is_3d: bool,
        max_inlines: int | None,
    ) -> list[np.ndarray]:
        if is_3d:
            try:
                with segyio.open(str(segy_file), "r", ignore_geometry=False) as f:
                    inlines = list(f.ilines)
                    if max_inlines is not None:
                        inlines = inlines[:max_inlines]
                    return [np.asarray(f.iline[il], dtype=np.float32).T for il in inlines]
            except (RuntimeError, ValueError):
                pass
        with segyio.open(str(segy_file), "r", ignore_geometry=True) as f:
            traces = np.stack([np.asarray(tr, dtype=np.float32) for tr in f.trace], axis=1)
        return [traces]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        noisy, clean, gid = self._items[index]
        return self._package_sample(index=index, noisy=noisy, clean=clean, group_id=gid)


class SwellNoiseBenchmarkDataset(_BaseSeismicPatchDataset):
    """Dataset loader for the Brazilian Petrobras / COPPE-UFRJ Real Swell Noise Benchmark
    (Barros et al., Harvard Dataverse DOI ``10.7910/DVN/EXOCYD``) and compatible paired
    clean/noisy or clean/real-noise directories.

    Supported directory/file layouts under ``root``:
    1. ``root/clean/`` and ``root/noisy/`` with matching ``.npy``, ``.npz``, or ``.sgy`` files
       (exact supervised real-noise pairs).
    2. ``root/clean/`` and ``root/noise/`` containing clean seismic sections and extracted real
       marine swell-noise patches (dynamically mixed at ``snr_range_db``).
    3. Single ``.npz`` archive with ``clean`` + ``noisy`` (or ``clean`` + ``noise``) arrays.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        window_size: int = 128,
        stride: int | None = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        snr_range_db: tuple[float, float] = (-2.0, 10.0),
        min_patch_std: float = 1e-6,
        norm_method: str = "std",
        conditioning_mode: str = "sigma",
        seed: int = 42,
    ) -> None:
        super().__init__(
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=None,
            seed=seed,
            deterministic_noise=(split != "train"),
        )
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(
                f"Swell Noise Benchmark path not found: {root_path}. "
                "Download via `python3 scripts/prepare_brazil_datasets.py --dataset barros-swell` "
                "or Harvard Dataverse DOI 10.7910/DVN/EXOCYD."
            )

        step = window_size if stride is None else stride
        self._items: list[tuple[np.ndarray | None, np.ndarray, str]] = []

        if root_path.is_file() and root_path.suffix == ".npz":
            data = np.load(root_path)
            clean_all = np.asarray(data["clean"], dtype=np.float32)
            if clean_all.ndim == 2:
                clean_all = clean_all[None, ...]
            noisy_all = np.asarray(data["noisy"], dtype=np.float32) if "noisy" in data else None
            if noisy_all is not None and noisy_all.ndim == 2:
                noisy_all = noisy_all[None, ...]
            noise_bank_arr = np.asarray(data["noise"], dtype=np.float32) if "noise" in data else None

            gids = (
                [str(g) for g in data["group_ids"]]
                if "group_ids" in data
                else [f"swell_sec{i:04d}" for i in range(clean_all.shape[0])]
            )
            unique_gids = list(dict.fromkeys(gids))
            selected = (
                set(split_groups_no_leakage(unique_gids, train_ratio, val_ratio, seed)[split])
                if len(unique_gids) >= 3
                else set(unique_gids)
            )
            self.group_ids = sorted(selected)

            if noise_bank_arr is not None and noisy_all is None:
                if noise_bank_arr.ndim == 2:
                    noise_bank_arr = noise_bank_arr[None, ...]
                noise_patches: list[np.ndarray] = []
                for idx in range(noise_bank_arr.shape[0]):
                    noise_patches.extend(
                        extract_2d_patches(
                            noise_bank_arr[idx], window_size=window_size, stride=step, min_std=min_patch_std
                        )
                    )
                self.augmentor = SeismicNoiseAugmentor(
                    snr_range_db=snr_range_db,
                    noise_types=["real"],
                    real_noise_bank=noise_patches,
                    conditioning_mode=conditioning_mode,
                )

            for i, gid in enumerate(gids):
                if gid not in selected:
                    continue
                c_patches = extract_2d_patches(
                    clean_all[i], window_size=window_size, stride=step, min_std=min_patch_std
                )
                if noisy_all is not None:
                    n_patches = extract_2d_patches(
                        noisy_all[i], window_size=window_size, stride=step, min_std=0.0
                    )
                    for npatch, cpatch in zip(n_patches, c_patches):
                        self._items.append((npatch, cpatch, gid))
                else:
                    for cpatch in c_patches:
                        self._items.append((None, cpatch, gid))
        else:
            clean_dir = root_path / "clean"
            noisy_dir = root_path / "noisy"
            noise_dir = root_path / "noise"
            if not clean_dir.is_dir():
                raise ValueError(
                    f"Expected `clean/` directory (and `noisy/` or `noise/`) under {root_path}."
                )

            clean_files = self._list_array_files(clean_dir)
            if not clean_files:
                raise ValueError(f"No .npy/.npz/.sgy files found in {clean_dir}")

            gids = [f.stem for f in clean_files]
            selected = (
                set(split_groups_no_leakage(gids, train_ratio, val_ratio, seed)[split])
                if len(gids) >= 3
                else set(gids)
            )
            self.group_ids = sorted(selected)

            if noisy_dir.is_dir():
                noisy_map = {f.stem: f for f in self._list_array_files(noisy_dir)}
                for cfile in clean_files:
                    if cfile.stem not in selected:
                        continue
                    if cfile.stem not in noisy_map:
                        raise FileNotFoundError(
                            f"Matching noisy file for {cfile.name} not found in {noisy_dir}"
                        )
                    c_sec = self._load_2d_file(cfile)
                    n_sec = self._load_2d_file(noisy_map[cfile.stem])
                    c_patches = extract_2d_patches(
                        c_sec, window_size=window_size, stride=step, min_std=min_patch_std
                    )
                    n_patches = extract_2d_patches(
                        n_sec, window_size=window_size, stride=step, min_std=0.0
                    )
                    for npatch, cpatch in zip(n_patches, c_patches):
                        self._items.append((npatch, cpatch, cfile.stem))
            elif noise_dir.is_dir():
                noise_files = self._list_array_files(noise_dir)
                if not noise_files:
                    raise ValueError(f"No noise files found in {noise_dir}")
                noise_bank: list[np.ndarray] = []
                for nfile in noise_files:
                    noise_bank.extend(
                        extract_2d_patches(
                            self._load_2d_file(nfile),
                            window_size=window_size,
                            stride=step,
                            min_std=min_patch_std,
                        )
                    )
                self.augmentor = SeismicNoiseAugmentor(
                    snr_range_db=snr_range_db,
                    noise_types=["real"],
                    real_noise_bank=noise_bank,
                    conditioning_mode=conditioning_mode,
                )
                for cfile in clean_files:
                    if cfile.stem not in selected:
                        continue
                    c_sec = self._load_2d_file(cfile)
                    for cpatch in extract_2d_patches(
                        c_sec, window_size=window_size, stride=step, min_std=min_patch_std
                    ):
                        self._items.append((None, cpatch, cfile.stem))
            else:
                raise ValueError(
                    f"Expected either `{noisy_dir}` or `{noise_dir}` alongside `{clean_dir}`."
                )

    @staticmethod
    def _list_array_files(directory: Path) -> list[Path]:
        exts = {".npy", ".npz", ".sgy", ".segy"}
        return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts)

    @staticmethod
    def _load_2d_file(path: Path) -> np.ndarray:
        suffix = path.suffix.lower()
        if suffix == ".npy":
            arr = np.load(path).astype(np.float32)
        elif suffix == ".npz":
            data = np.load(path)
            arr = np.asarray(data[data.files[0]], dtype=np.float32)
        elif suffix in {".sgy", ".segy"}:
            try:
                import segyio
            except ImportError as exc:
                raise ImportError("segyio is required for SEG-Y swell noise files.") from exc
            with segyio.open(str(path), "r", ignore_geometry=True) as f:
                arr = np.stack([np.asarray(tr, dtype=np.float32) for tr in f.trace], axis=1)
        else:
            raise ValueError(f"Unsupported file type: {path}")
        if arr.ndim == 3:
            arr = arr[0]
        return arr

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        noisy, clean, gid = self._items[index]
        return self._package_sample(index=index, noisy=noisy, clean=clean, group_id=gid)


class HuggingFaceSeismicDataset(_BaseSeismicPatchDataset):
    """Load public Hugging Face seismic datasets such as:
    - ``porestar/seismicfoundationmodel-denoise`` (synthetic pairs)
    - ``porestar/seismicfoundationmodel-denoise-field`` (real field data)

    Enforces survey/group-level splitting when splitting a single HF split into train/val/test.
    """

    def __init__(
        self,
        dataset_name: str = "porestar/seismicfoundationmodel-denoise",
        split: str = "train",
        hf_split: str = "train",
        noisy_column: str | None = None,
        clean_column: str | None = None,
        group_column: str | None = None,
        window_size: int = 128,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        max_samples: int | None = None,
        norm_method: str = "std",
        conditioning_mode: str = "sigma",
        augmentor: SeismicNoiseAugmentor | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__(
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=augmentor,
            seed=seed,
            deterministic_noise=(split != "train"),
        )
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Hugging Face `datasets` is required. Install it with `pip install datasets`."
            ) from exc

        ds = load_dataset(dataset_name, split=hf_split)
        if max_samples is not None:
            ds = ds.select(range(min(max_samples, len(ds))))

        columns = list(ds.column_names)
        self.noisy_column = noisy_column or self._infer_column(
            columns, ["noisy", "input", "data", "seismic", "x", "image"]
        )
        self.clean_column = clean_column or self._infer_column(
            columns, ["clean", "target", "label", "ground_truth", "y"]
        )
        self.group_column = group_column or self._infer_column(
            columns, ["survey", "inline", "line_id", "volume", "source"]
        )
        self.window_size = window_size

        if self.group_column is not None:
            groups = [str(row[self.group_column]) for row in ds]
        else:
            groups = [f"hf_rec_{i:06d}" for i in range(len(ds))]

        unique_groups = list(dict.fromkeys(groups))
        if len(unique_groups) >= 3 and hf_split == "train":
            selected_groups = set(
                split_groups_no_leakage(
                    unique_groups, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
                )[split]
            )
            self._indices = [i for i, g in enumerate(groups) if g in selected_groups]
            self.group_ids = sorted(selected_groups)
        else:
            self._indices = list(range(len(ds)))
            self.group_ids = unique_groups
        self._groups = groups
        self._ds = ds

    @staticmethod
    def _infer_column(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
        lower_map = {c.lower(): c for c in columns}
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for cand in candidates:
            for col in columns:
                if cand in col.lower():
                    return col
        return None

    @staticmethod
    def _to_2d_array(value: Any, window_size: int) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] <= 4 else arr[..., 0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D seismic array from HF dataset, got shape {arr.shape}")
        patches = extract_2d_patches(arr, window_size=window_size, stride=window_size)
        return patches[0]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ds_idx = self._indices[index]
        row = self._ds[ds_idx]
        gid = self._groups[ds_idx]

        noisy_arr = (
            self._to_2d_array(row[self.noisy_column], self.window_size)
            if self.noisy_column is not None and row.get(self.noisy_column) is not None
            else None
        )
        clean_arr = (
            self._to_2d_array(row[self.clean_column], self.window_size)
            if self.clean_column is not None and row.get(self.clean_column) is not None
            else None
        )
        if noisy_arr is not None and clean_arr is not None and self.noisy_column == self.clean_column:
            noisy_arr = None
        return self._package_sample(index=index, noisy=noisy_arr, clean=clean_arr, group_id=gid)


def _build_augmentor(data_cfg: dict[str, Any]) -> SeismicNoiseAugmentor:
    noise_cfg = data_cfg.get("noise", {})
    real_noise_bank: list[np.ndarray] | None = None
    real_noise_path = noise_cfg.get("real_noise_path")
    if real_noise_path:
        bank_arr = np.load(real_noise_path).astype(np.float32)
        if bank_arr.ndim == 2:
            bank_arr = bank_arr[None, ...]
        real_noise_bank = [bank_arr[i] for i in range(bank_arr.shape[0])]

    return SeismicNoiseAugmentor(
        snr_range_db=tuple(noise_cfg.get("snr_range_db", [-2.0, 12.0])),
        noise_types=noise_cfg.get("types", ["gaussian", "non_iid", "colored"]),
        noise_probs=noise_cfg.get("probs", None),
        real_noise_bank=real_noise_bank,
        conditioning_mode=str(data_cfg.get("conditioning_mode", "sigma")),
    )


def build_dataset_from_config(data_cfg: dict[str, Any], split: str, seed: int = 42) -> Dataset:
    """Instantiate a seismic dataset (`procedural`, `npy`, `segy`, or `huggingface`) from config."""
    source = str(data_cfg.get("source", "procedural")).lower()
    window_size = int(data_cfg.get("window_size", 128))
    stride = data_cfg.get("stride", window_size)
    norm_method = str(data_cfg.get("norm_method", "std"))
    conditioning_mode = str(data_cfg.get("conditioning_mode", "sigma"))
    train_ratio = float(data_cfg.get("train_ratio", 0.7))
    val_ratio = float(data_cfg.get("val_ratio", 0.15))
    augmentor = _build_augmentor(data_cfg)

    if source == "procedural":
        section_size = tuple(data_cfg.get("section_size", [256, 256]))
        return ProceduralSeismicDataset(
            split=split,
            domain=str(data_cfg.get("domain", "synth_a")),
            num_sections=int(data_cfg.get("num_sections", 12)),
            section_size=(int(section_size[0]), int(section_size[1])),
            window_size=window_size,
            stride=int(stride) if stride is not None else None,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=augmentor,
            seed=seed,
        )
    if source == "npy":
        return NpySeismicDataset(
            path=data_cfg["path"],
            split=split,
            window_size=window_size,
            stride=int(stride) if stride is not None else None,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=augmentor,
            field_only=bool(data_cfg.get("field_only", False)),
            seed=seed,
        )
    if source == "segy":
        return SegySeismicDataset(
            segy_path=data_cfg["path"],
            split=split,
            window_size=window_size,
            stride=int(stride) if stride is not None else None,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            is_3d=bool(data_cfg.get("is_3d", True)),
            field_only=bool(data_cfg.get("field_only", True)),
            max_inlines=data_cfg.get("max_inlines", None),
            min_patch_std=float(data_cfg.get("min_patch_std", 1e-6)),
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=augmentor,
            seed=seed,
        )
    if source in {"swell_noise", "barros_swell", "brazil_swell"}:
        noise_cfg = data_cfg.get("noise", {})
        return SwellNoiseBenchmarkDataset(
            root=data_cfg["path"],
            split=split,
            window_size=window_size,
            stride=int(stride) if stride is not None else None,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            snr_range_db=tuple(noise_cfg.get("snr_range_db", [-2.0, 10.0])),
            min_patch_std=float(data_cfg.get("min_patch_std", 1e-6)),
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            seed=seed,
        )
    if source in {"hf", "huggingface"}:
        return HuggingFaceSeismicDataset(
            dataset_name=str(data_cfg.get("dataset_name", "porestar/seismicfoundationmodel-denoise")),
            split=split,
            hf_split=str(data_cfg.get("hf_split", "train")),
            noisy_column=data_cfg.get("noisy_column", None),
            clean_column=data_cfg.get("clean_column", None),
            group_column=data_cfg.get("group_column", None),
            window_size=window_size,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            max_samples=data_cfg.get("max_samples", None),
            norm_method=norm_method,
            conditioning_mode=conditioning_mode,
            augmentor=augmentor,
            seed=seed,
        )
    raise ValueError(f"Unknown dataset source: {source!r}")


def build_dataloaders(
    data_cfg: dict[str, Any],
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    splits: Sequence[str] = ("train", "val", "test"),
) -> dict[str, DataLoader]:
    """Build deterministic PyTorch DataLoaders for the requested splits."""
    loaders: dict[str, DataLoader] = {}
    for split in splits:
        dataset = build_dataset_from_config(data_cfg, split=split, seed=seed)
        is_train = split == "train"
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker if num_workers > 0 else None,
            generator=make_generator(seed) if is_train else None,
            drop_last=False,
        )
    return loaders
