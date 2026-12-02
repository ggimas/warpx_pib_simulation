#!/usr/bin/env python3
"""Initial environment setup for warpx_pib_simulation.

Checks required dependencies and installs what is missing when possible.
- Python packages in requirements.txt are installed via pip if missing.
- WarpX/pywarpx is checked; if missing, the script attempts installation via
  conda/mamba/micromamba when available, otherwise prints manual instructions.

Re-running is safe: satisfied requirements are skipped.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = REPO_ROOT / "requirements.txt"

# (pip_name, import_name, required)
PIP_DEPS = [
    ("numpy", "numpy", True),
    ("pyyaml", "yaml", True),
    ("flask", "flask", False),
    ("matplotlib", "matplotlib", False),
]


def run(cmd, check=False, capture=False, env=None):
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=check, capture_output=capture, text=True, env=env)


def module_available(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def pip_install(packages):
    if not packages:
        return True
    cmd = [sys.executable, "-m", "pip", "install", *packages]
    res = run(cmd)
    return res.returncode == 0


def conda_cmd():
    for name in ("micromamba", "mamba", "conda"):
        path = shutil.which(name)
        if path:
            return [path]
    return None


def check_pywarpx():
    if module_available("pywarpx"):
        try:
            mod = __import__("pywarpx")
            ver = getattr(mod, "__version__", "unknown")
            return True, ver
        except Exception as e:
            return False, str(e)
    return False, "not found"


def try_install_pywarpx(auto: bool) -> tuple[bool, str]:
    ok, info = check_pywarpx()
    if ok:
        return True, f"pywarpx already available ({info})"

    cm = conda_cmd()
    if not cm:
        return False, (
            "pywarpx not found and no conda/mamba/micromamba detected. "
            "Install WarpX manually, e.g.:\n"
            "  conda create -n warpx -c conda-forge warpx pywarpx openpmd-api yt matplotlib flask pyyaml numpy\n"
            "  conda activate warpx\n"
            "or build from source with -DWarpX_PYTHON=ON."
        )

    pkgs = ["-c", "conda-forge", "warpx", "pywarpx", "openpmd-api", "yt"]
    # Use install into current environment when possible
    if cm[0].endswith("conda"):
        cmd = cm + ["install", "-y", *pkgs]
    elif cm[0].endswith("mamba"):
        cmd = cm + ["install", "-y", *pkgs]
    else:  # micromamba
        cmd = cm + ["install", "-y", *pkgs]

    if not auto:
        return False, (
            f"pywarpx not found. Conda-like installer detected ({cm[0]}). "
            f"Re-run with --install to attempt:\n  {' '.join(cmd)}\n"
            "Or install manually as preferred."
        )

    print(f"Attempting to install WarpX/pywarpx using: {cm[0]}")
    res = run(cmd)
    if res.returncode != 0:
        return False, "Automatic WarpX installation failed; see output above for details."
    ok, info = check_pywarpx()
    if ok:
        return True, f"pywarpx installed ({info})"
    return False, "Installer completed but pywarpx is still not importable in this Python environment."


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install", action="store_true", help="Install missing dependencies when possible")
    p.add_argument("--skip-warpx", action="store_true", help="Skip WarpX/pywarpx checks/installation")
    p.add_argument("--json", action="store_true", help="Print summary as JSON")
    args = p.parse_args()

    summary = {"python": sys.version.split()[0], "pip": {}, "warpx": {}, "actions": []}

    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    print(f"Repo: {REPO_ROOT}")

    # Pip deps
    missing = []
    for pip_name, import_name, required in PIP_DEPS:
        present = module_available(import_name)
        summary["pip"][pip_name] = {"present": present, "required": required}
        status = "ok" if present else ("missing (required)" if required else "missing (optional)")
        print(f"  - {pip_name}: {status}")
        if not present:
            missing.append(pip_name)

    if missing:
        if args.install:
            print("Installing missing Python packages via pip...")
            ok = pip_install(missing)
            summary["actions"].append({"pip_install": missing, "ok": ok})
            if ok:
                # recheck
                for pip_name, import_name, _ in PIP_DEPS:
                    summary["pip"][pip_name]["present"] = module_available(import_name)
        else:
            print("Run with --install to install missing Python packages via pip.")

    # WarpX
    if not args.skip_warpx:
        ok, info = check_pywarpx()
        summary["warpx"] = {"present": ok, "info": info}
        print(f"  - pywarpx: {'ok' if ok else 'missing'} ({info})")
        if not ok:
            wok, winfo = try_install_pywarpx(auto=args.install)
            summary["warpx"].update({"install_ok": wok, "install_info": winfo})
            print(f"    {winfo}")
    else:
        summary["warpx"] = {"skipped": True}
        print("  - pywarpx: skipped")

    # Final status
    required_ok = all(v["present"] for v in summary["pip"].values() if v.get("required"))
    warpx_ok = bool(summary.get("warpx", {}).get("present")) or bool(summary.get("warpx", {}).get("skipped"))
    ready_basic = required_ok
    ready_sim = required_ok and bool(summary.get("warpx", {}).get("present"))
    summary["ready"] = {"basic_tools": ready_basic, "simulation": ready_sim}

    print("\nSummary:")
    print(f"  Basic tools ready (config/UI/viz helpers): {ready_basic}")
    print(f"  Simulation ready (pywarpx available): {ready_sim}")

    if args.json:
        print(json.dumps(summary, indent=2))

    return 0 if ready_basic else 1


if __name__ == "__main__":
    raise SystemExit(main())
