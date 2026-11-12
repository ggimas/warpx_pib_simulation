#!/usr/bin/env python3
"""Post-processing visualizations for tst_WarpX WarpX diagnostics.

Produces multiple aggregate field-intensity plots:
- Line profiles of |E| and |B| along domain centerlines
- 2D slice heatmaps of |E| and |B|
- Quiver (vector) plots of E and B on a slice

This script attempts to read data via yt (plotfiles/openPMD) or openpmd-api.
Availability depends on installed packages and diagnostic format.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:
    print(f"matplotlib is required for visualization: {e}", file=sys.stderr)
    sys.exit(2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diag", required=True, help="Path to diagnostics directory or dataset pattern")
    p.add_argument("--out", default="outputs/figures", help="Output directory for figures")
    p.add_argument("--field-prefix", default="diag_fields", help="Diagnostic name/prefix to search for")
    p.add_argument("--slice-axis", default="z", choices=["x", "y", "z"], help="Axis normal to 2D slice/quiver")
    p.add_argument("--slice-index", default="center", help="Slice index (int) or 'center'")
    return p.parse_args()


def find_datasets(diag: str, prefix: str):
    p = Path(diag)
    candidates = []
    if p.is_dir():
        # common patterns: openPMD .h5/.bp, plotfile dirs, prefixed subdirs
        patterns = [
            str(p / prefix / "*"),
            str(p / f"{prefix}*" / "*"),
            str(p / "*" / "*"),
            str(p / "*.h5"),
            str(p / "**" / "*.h5"),
            str(p / "**" / f"{prefix}*"),
        ]
        for pat in patterns:
            candidates.extend(glob.glob(pat, recursive=True))
    else:
        candidates.extend(glob.glob(diag, recursive=True))
    # prefer files/dirs that look like datasets
    uniq = []
    seen = set()
    for c in sorted(candidates):
        if c in seen:
            continue
        seen.add(c)
        base = os.path.basename(c)
        if base.endswith(".h5") or base.endswith(".bp") or "openpmd" in c.lower() or base.startswith(prefix):
            uniq.append(c)
    return uniq


def try_load_with_yt(dataset: str):
    try:
        import yt  # type: ignore

        ds = yt.load(dataset)
        return ("yt", ds)
    except Exception:
        return None


def extract_fields_yt(ds) -> Optional[Dict[str, np.ndarray]]:
    # Try to cover common WarpX/yt field names
    try:
        ad = ds.covering_grid(level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions)
        names = [f[1] for f in ds.field_list]
        def get_comp(candidates):
            for n in candidates:
                for f in ds.field_list:
                    if f[1] == n or f[1].endswith(n):
                        return np.array(ad[f].squeeze())
            return None
        Ex = get_comp(["Ex", "E_x"])
        Ey = get_comp(["Ey", "E_y"])
        Ez = get_comp(["Ez", "E_z"])
        Bx = get_comp(["Bx", "B_x"])
        By = get_comp(["By", "B_y"])
        Bz = get_comp(["Bz", "B_z"])
        if any(v is None for v in [Ex, Ey, Ez, Bx, By, Bz]):
            # Not all components available
            return None
        return {"Ex": Ex, "Ey": Ey, "Ez": Ez, "Bx": Bx, "By": By, "Bz": Bz}
    except Exception:
        return None


def magnitude(vec: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    return np.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)


def save_line_profiles(fields: Dict[str, np.ndarray], out: Path, tag: str) -> None:
    Ex, Ey, Ez = fields["Ex"], fields["Ey"], fields["Ez"]
    Bx, By, Bz = fields["Bx"], fields["By"], fields["Bz"]
    Emag = magnitude((Ex, Ey, Ez))
    Bmag = magnitude((Bx, By, Bz))

    nx, ny, nz = Emag.shape[:3]
    cx, cy, cz = nx // 2, ny // 2, nz // 2

    fig, axes = plt.subplots(3, 1, figsize=(8, 10), constrained_layout=True)
    for ax, arrE, arrB, label, idx in [
        (axes[0], Emag[:, cy, cz], Bmag[:, cy, cz], "x (cell)", np.arange(nx)),
        (axes[1], Emag[cx, :, cz], Bmag[cx, :, cz], "y (cell)", np.arange(ny)),
        (axes[2], Emag[cx, cy, :], Bmag[cx, cy, :], "z (cell)", np.arange(nz)),
    ]:
        ax.plot(idx, arrE, label="|E| [V/m]")
        ax.set_xlabel(label)
        ax.set_ylabel("|E|")
        ax2 = ax.twinx()
        ax2.plot(idx, arrB, "r--", label="|B| [T]")
        ax2.set_ylabel("|B|")
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc="best")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Aggregate field intensity line profiles ({tag})")
    fig.savefig(out / f"{tag}_line_profiles.png", dpi=150)
    plt.close(fig)


def _slice(arr: np.ndarray, axis: str, idx):
    if axis == "x":
        sl = arr[idx, :, :]
    elif axis == "y":
        sl = arr[:, idx, :]
    else:
        sl = arr[:, :, idx]
    return np.asarray(sl)


def save_slice_and_quiver(fields: Dict[str, np.ndarray], out: Path, tag: str, axis: str, slice_index) -> None:
    Ex, Ey, Ez = fields["Ex"], fields["Ey"], fields["Ez"]
    Bx, By, Bz = fields["Bx"], fields["By"], fields["Bz"]
    Emag = magnitude((Ex, Ey, Ez))
    Bmag = magnitude((Bx, By, Bz))

    shape = Emag.shape
    ax_i = {"x": 0, "y": 1, "z": 2}[axis]
    n = shape[ax_i]
    idx = (n // 2) if slice_index == "center" else int(slice_index)
    idx = max(0, min(n - 1, idx))

    # Heatmaps
    for name, arr in [("E", Emag), ("B", Bmag)]:
        sl = _slice(arr, axis, idx)
        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        im = ax.imshow(sl.T, origin="lower", aspect="auto")
        ax.set_title(f"|{name}| slice ({axis}={idx}) - {tag}")
        ax.set_xlabel({"x": "y", "y": "x", "z": "x"}[axis])
        ax.set_ylabel({"x": "z", "y": "z", "z": "y"}[axis])
        fig.colorbar(im, ax=ax, label=f"|{name}|")
        fig.savefig(out / f"{tag}_{name}mag_slice_{axis}{idx}.png", dpi=150)
        plt.close(fig)

    # Quiver plots (vector components in plane)
    if axis == "z":
        uE, vE = _slice(Ex, axis, idx), _slice(Ey, axis, idx)
        uB, vB = _slice(Bx, axis, idx), _slice(By, axis, idx)
        xlabel, ylabel = "x", "y"
    elif axis == "y":
        uE, vE = _slice(Ex, axis, idx), _slice(Ez, axis, idx)
        uB, vB = _slice(Bx, axis, idx), _slice(Bz, axis, idx)
        xlabel, ylabel = "x", "z"
    else:  # x
        uE, vE = _slice(Ey, axis, idx), _slice(Ez, axis, idx)
        uB, vB = _slice(By, axis, idx), _slice(Bz, axis, idx)
        xlabel, ylabel = "y", "z"

    step = max(1, min(uE.shape[0], uE.shape[1]) // 20)
    X, Y = np.meshgrid(np.arange(0, uE.shape[0], step), np.arange(0, uE.shape[1], step), indexing="ij")

    for name, u, v in [("E", uE, vE), ("B", uB, vB)]:
        mag = np.sqrt(u ** 2 + v ** 2)
        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        im = ax.imshow(mag.T, origin="lower", aspect="auto", alpha=0.6)
        ax.quiver(X, Y, u[::step, ::step], v[::step, ::step], color="w")
        ax.set_title(f"{name}-field quiver on slice ({axis}={idx}) - {tag}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, label=f"|{name}_plane|")
        fig.savefig(out / f"{tag}_{name}_quiver_{axis}{idx}.png", dpi=150)
        plt.close(fig)


def main() -> int:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    datasets = find_datasets(args.diag, args.field_prefix)
    if not datasets:
        print(f"No datasets found under {args.diag} (prefix={args.field_prefix}).", file=sys.stderr)
        print("Run the simulation to generate diagnostics first.", file=sys.stderr)
        return 1

    # Try latest-looking dataset
    dataset = sorted(datasets)[-1]
    print(f"Using dataset: {dataset}")

    loaded = try_load_with_yt(dataset)
    if loaded and loaded[0] == "yt":
        fields = extract_fields_yt(loaded[1])
        if fields is None:
            print("Loaded with yt but could not extract Ex/Ey/Ez/Bx/By/Bz fields.", file=sys.stderr)
            return 2
        tag = Path(dataset).name.replace("/", "_").replace(" ", "_")
        save_line_profiles(fields, out, tag)
        save_slice_and_quiver(fields, out, tag, args.slice_axis, args.slice_index)
        print(f"Saved visualizations to: {out}")
        return 0

    print(
        "Could not load diagnostics with yt. Install yt/openpmd-api and ensure "
        "WarpX diagnostics are in a supported format (plotfile/openPMD).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
