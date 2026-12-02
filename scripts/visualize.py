#!/usr/bin/env python3
"""Post-processing visualizations for warpx_pib_simulation WarpX diagnostics.

Produces multiple aggregate field-intensity plots:
- Line profiles of |E| and |B| along domain centerlines
- 2D slice heatmaps of |E| and |B|
- Quiver (vector) plots of E and B on a slice

This script attempts to read data via yt (plotfiles/openPMD).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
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


def _dataset_sort_key(path: str):
    name = os.path.basename(path.rstrip("/"))
    nums = re.findall(r"(\d+)", name)
    step = int(nums[-1]) if nums else -1
    is_old = 1 if ".old" in name else 0
    return (step, -is_old, name)


def find_datasets(diag: str, prefix: str):
    p = Path(diag)
    candidates = []
    if p.is_dir():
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
    # prefer files/dirs that look like datasets (ignore .old backups)
    uniq = []
    seen = set()
    for c in sorted(candidates):
        if c in seen:
            continue
        seen.add(c)
        base = os.path.basename(c.rstrip("/"))
        if ".old" in base:
            continue
        if base.endswith(".h5") or base.endswith(".bp") or "openpmd" in c.lower() or base.startswith(prefix):
            uniq.append(c)
    uniq.sort(key=_dataset_sort_key)
    return uniq
def try_load_with_yt(dataset: str):
    try:
        import yt  # type: ignore

        ds = yt.load(dataset)
        return ("yt", ds)
    except Exception:
        return None


def extract_fields_yt(ds) -> Optional[Dict[str, Any]]:
    try:
        ad = ds.covering_grid(level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions)
        def get_comp(candidates):
            for n in candidates:
                for f in ds.field_list:
                    if f[1] == n or f[1].endswith(n):
                        return np.array(ad[f].squeeze(), dtype=float)
            return None
        Ex = get_comp(["Ex", "E_x"])
        Ey = get_comp(["Ey", "E_y"])
        Ez = get_comp(["Ez", "E_z"])
        Bx = get_comp(["Bx", "B_x"])
        By = get_comp(["By", "B_y"])
        Bz = get_comp(["Bz", "B_z"])
        if any(v is None for v in [Ex, Ey, Ez, Bx, By, Bz]):
            return None

        le = np.array(ds.domain_left_edge.to("m").d, dtype=float)
        re = np.array(ds.domain_right_edge.to("m").d, dtype=float)
        dims = np.array(ds.domain_dimensions, dtype=int)
        coords = [np.linspace(le[i], re[i], dims[i]) for i in range(3)]
        try:
            t_s = float(ds.current_time.to("s").d)
        except Exception:
            t_s = float(ds.current_time)

        return {
            "Ex": Ex, "Ey": Ey, "Ez": Ez, "Bx": Bx, "By": By, "Bz": Bz,
            "coords_m": coords, "time_s": t_s,
            "extent_x_m": (le[0], re[0]), "extent_y_m": (le[1], re[1]), "extent_z_m": (le[2], re[2]),
        }
    except Exception:
        return None


def magnitude(vec: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    return np.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)


def save_line_profiles(fields: Dict[str, Any], out: Path, tag: str) -> None:
    Ex, Ey, Ez = fields["Ex"], fields["Ey"], fields["Ez"]
    Bx, By, Bz = fields["Bx"], fields["By"], fields["Bz"]
    Emag = magnitude((Ex, Ey, Ez))
    Bmag = magnitude((Bx, By, Bz))
    x, y, z = fields["coords_m"]

    nx, ny, nz = Emag.shape[:3]
    cx, cy, cz = nx // 2, ny // 2, nz // 2

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), constrained_layout=True)
    panels = [
        (axes[0], x, Emag[:, cy, cz], Bmag[:, cy, cz], "x (m)", f"y={y[cy]:.3e} m, z={z[cz]:.3e} m"),
        (axes[1], y, Emag[cx, :, cz], Bmag[cx, :, cz], "y (m)", f"x={x[cx]:.3e} m, z={z[cz]:.3e} m"),
        (axes[2], z, Emag[cx, cy, :], Bmag[cx, cy, :], "z (m)", f"x={x[cx]:.3e} m, y={y[cy]:.3e} m"),
    ]
    for ax, coord, arrE, arrB, xlabel, subtitle in panels:
        l1 = ax.plot(coord, arrE, label="|E| (V/m)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("|E| (V/m)")
        ax2 = ax.twinx()
        l2 = ax2.plot(coord, arrB, "r--", label="|B| (T)")
        ax2.set_ylabel("|B| (T)")
        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        ax.legend(lines, labels, loc="best")
        ax.set_title(subtitle, fontsize=9)
        ax.grid(True, alpha=0.3)
    t_s = fields.get("time_s", None)
    t_txt = f", t={t_s:.3e} s" if t_s is not None else ""
    fig.suptitle(f"Aggregate field intensity line profiles ({tag}{t_txt})")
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


def save_slice_and_quiver(fields: Dict[str, Any], out: Path, tag: str, axis: str, slice_index) -> None:
    Ex, Ey, Ez = fields["Ex"], fields["Ey"], fields["Ez"]
    Bx, By, Bz = fields["Bx"], fields["By"], fields["Bz"]
    Emag = magnitude((Ex, Ey, Ez))
    Bmag = magnitude((Bx, By, Bz))
    coords = fields["coords_m"]
    t_s = fields.get("time_s", None)
    t_txt = f", t={t_s:.3e} s" if t_s is not None else ""

    shape = Emag.shape
    ax_i = {"x": 0, "y": 1, "z": 2}[axis]
    n = shape[ax_i]
    idx = (n // 2) if slice_index == "center" else int(slice_index)
    idx = max(0, min(n - 1, idx))

    if axis == "z":
        xlab, ylab = "x (m)", "y (m)"
        extent = [coords[0][0], coords[0][-1], coords[1][0], coords[1][-1]]
        plane_val = coords[2][idx]
    elif axis == "y":
        xlab, ylab = "x (m)", "z (m)"
        extent = [coords[0][0], coords[0][-1], coords[2][0], coords[2][-1]]
        plane_val = coords[1][idx]
    else:
        xlab, ylab = "y (m)", "z (m)"
        extent = [coords[1][0], coords[1][-1], coords[2][0], coords[2][-1]]
        plane_val = coords[0][idx]

    for name, arr, unit in [("E", Emag, "V/m"), ("B", Bmag, "T")]:
        sl = _slice(arr, axis, idx)
        fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
        im = ax.imshow(sl.T, origin="lower", aspect="auto", extent=extent)
        ax.set_title(f"|{name}| slice ({axis}={plane_val:.3e} m, idx={idx}) - {tag}{t_txt}")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        fig.colorbar(im, ax=ax, label=f"|{name}| ({unit})")
        fig.savefig(out / f"{tag}_{name}mag_slice_{axis}{idx}.png", dpi=150)
        plt.close(fig)

    # Quiver plots (vector components in plane)
    if axis == "z":
        uE, vE = _slice(Ex, axis, idx), _slice(Ey, axis, idx)
        uB, vB = _slice(Bx, axis, idx), _slice(By, axis, idx)
        xlabel, ylabel = "x (m)", "y (m)"
        Xc, Yc = np.meshgrid(coords[0], coords[1], indexing="ij")
    elif axis == "y":
        uE, vE = _slice(Ex, axis, idx), _slice(Ez, axis, idx)
        uB, vB = _slice(Bx, axis, idx), _slice(Bz, axis, idx)
        xlabel, ylabel = "x (m)", "z (m)"
        Xc, Yc = np.meshgrid(coords[0], coords[2], indexing="ij")
    else:
        uE, vE = _slice(Ey, axis, idx), _slice(Ez, axis, idx)
        uB, vB = _slice(By, axis, idx), _slice(Bz, axis, idx)
        xlabel, ylabel = "y (m)", "z (m)"
        Xc, Yc = np.meshgrid(coords[1], coords[2], indexing="ij")

    step = max(1, min(uE.shape[0], uE.shape[1]) // 20)
    X = Xc[::step, ::step]
    Y = Yc[::step, ::step]

    for name, u, v, unit in [("E", uE, vE, "V/m"), ("B", uB, vB, "T")]:
        mag = np.sqrt(u ** 2 + v ** 2)
        fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
        im = ax.imshow(mag.T, origin="lower", aspect="auto", alpha=0.6, extent=extent)
        ax.quiver(X, Y, u[::step, ::step], v[::step, ::step], color="w")
        ax.set_title(f"{name}-field quiver ({axis}={plane_val:.3e} m, idx={idx}) - {tag}{t_txt}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, label=f"|{name}_plane| ({unit})")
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
