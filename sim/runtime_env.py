"""Runtime environment detection and dependency setup.

Used to adapt simulation execution to the local machine (CPU-only laptop,
NVIDIA GPU desktop, etc.). Checks requirements, can install missing Python
packages, and selects compute settings based on detected hardware.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PIP_DEPS = [
    ("numpy", "numpy", True),
    ("pyyaml", "yaml", True),
    ("flask", "flask", False),
    ("matplotlib", "matplotlib", False),
]


@dataclass
class RuntimeReport:
    python: str = ""
    platform: str = ""
    pip: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    warpx: Dict[str, Any] = field(default_factory=dict)
    gpu: Dict[str, Any] = field(default_factory=dict)
    compute_suggestion: Dict[str, Any] = field(default_factory=dict)
    actions: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "python": self.python,
            "platform": self.platform,
            "pip": self.pip,
            "warpx": self.warpx,
            "gpu": self.gpu,
            "compute_suggestion": self.compute_suggestion,
            "actions": self.actions,
            "warnings": self.warnings,
        }


def module_available(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def run_cmd(cmd: List[str], capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=capture, text=True)


def detect_nvidia_gpus() -> List[Dict[str, Any]]:
    gpus: List[Dict[str, Any]] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            res = run_cmd([smi, "--query-gpu=index,name", "--format=csv,noheader"])
            if res.returncode == 0:
                for line in res.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",", 1)]
                    if len(parts) == 2:
                        try:
                            idx = int(parts[0])
                        except Exception:
                            idx = len(gpus)
                        gpus.append({"id": idx, "name": parts[1], "backend": "cuda", "vendor": "nvidia"})
                    elif parts:
                        gpus.append({"id": len(gpus), "name": parts[0], "backend": "cuda", "vendor": "nvidia"})
        except Exception:
            pass
    # Fallback: CUDA_VISIBLE_DEVICES or presence of /dev/nvidia0
    if not gpus and Path("/dev/nvidia0").exists():
        gpus.append({"id": 0, "name": "NVIDIA GPU (detected)", "backend": "cuda", "vendor": "nvidia"})
    return gpus


def detect_amd_gpus() -> List[Dict[str, Any]]:
    gpus: List[Dict[str, Any]] = []
    rsmi = shutil.which("rocm-smi")
    if rsmi:
        try:
            res = run_cmd([rsmi, "--showproductname"])
            if res.returncode == 0 and res.stdout.strip():
                # Best-effort parse
                gpus.append({"id": 0, "name": "AMD GPU (ROCm detected)", "backend": "hip", "vendor": "amd"})
        except Exception:
            pass
    # Old Radeon (no ROCm compute) - visible via lspci sometimes, but not usable for WarpX GPU builds
    return gpus


def detect_gpus() -> Dict[str, Any]:
    nvidia = detect_nvidia_gpus()
    amd = detect_amd_gpus()
    preferred = nvidia[0] if nvidia else (amd[0] if amd else None)
    return {
        "nvidia": nvidia,
        "amd": amd,
        "has_nvidia_cuda": len(nvidia) > 0,
        "has_amd_rocm": len(amd) > 0,
        "preferred": preferred,
    }


def check_pywarpx() -> Tuple[bool, str]:
    if module_available("pywarpx"):
        try:
            mod = __import__("pywarpx")
            ver = getattr(mod, "__version__", "unknown")
            return True, str(ver)
        except Exception as e:
            return False, str(e)
    return False, "not found"


def pip_install(packages: List[str]) -> Tuple[bool, str]:
    if not packages:
        return True, "nothing to install"
    cmd = [sys.executable, "-m", "pip", "install", *packages]
    print("+", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = (res.stdout or "") + (res.stderr or "")
    if res.returncode == 0:
        return True, "ok"
    # Provide a concise hint for common managed-environment failures
    if "externally-managed-environment" in out or "externally managed" in out:
        return False, "pip install blocked by externally-managed Python environment (PEP 668). Use a virtualenv/conda env or install system packages."
    tail = "\n".join(out.strip().splitlines()[-6:]) if out.strip() else "pip install failed"
    return False, tail


def conda_cmd() -> Optional[List[str]]:
    for name in ("micromamba", "mamba", "conda"):
        path = shutil.which(name)
        if path:
            return [path]
    return None


def try_install_pywarpx(auto: bool, prefer_gpu: bool) -> Tuple[bool, str]:
    ok, info = check_pywarpx()
    if ok:
        return True, f"pywarpx already available ({info})"

    cm = conda_cmd()
    if not cm:
        return False, (
            "pywarpx not found and no conda/mamba/micromamba detected. "
            "Install WarpX manually (CPU or CUDA build matching this machine)."
        )

    pkgs = ["-c", "conda-forge", "warpx", "pywarpx", "openpmd-api", "yt"]
    cmd = cm + ["install", "-y", *pkgs]
    if not auto:
        return False, f"pywarpx not found. Re-run with install enabled to attempt: {' '.join(cmd)}"

    print(f"Attempting to install WarpX/pywarpx using: {cm[0]}")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        return False, "Automatic WarpX installation failed; see output above."
    ok, info = check_pywarpx()
    if ok:
        return True, f"pywarpx installed ({info})"
    return False, "Installer completed but pywarpx is still not importable in this Python environment."


def suggest_compute(gpu_info: Dict[str, Any], requested: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    requested = requested or {}
    use_gpu_req = requested.get("use_gpu")
    # If explicitly requested, respect when feasible; else auto-detect
    if use_gpu_req is True:
        if gpu_info.get("has_nvidia_cuda"):
            g = (gpu_info.get("nvidia") or [{}])[0]
            return {"use_gpu": True, "gpu_backend": "cuda", "device_id": int(requested.get("device_id", g.get("id", 0))), "reason": "requested+detected_nvidia"}
        if gpu_info.get("has_amd_rocm"):
            g = (gpu_info.get("amd") or [{}])[0]
            return {"use_gpu": True, "gpu_backend": "hip", "device_id": int(requested.get("device_id", g.get("id", 0))), "reason": "requested+detected_amd_rocm"}
        return {"use_gpu": False, "gpu_backend": requested.get("gpu_backend", "cuda"), "device_id": int(requested.get("device_id", 0)), "reason": "requested_gpu_but_no_supported_gpu_detected"}
    if use_gpu_req is False:
        return {"use_gpu": False, "gpu_backend": requested.get("gpu_backend", "cuda"), "device_id": int(requested.get("device_id", 0)), "reason": "requested_cpu"}
    # auto
    if gpu_info.get("has_nvidia_cuda"):
        g = (gpu_info.get("nvidia") or [{}])[0]
        return {"use_gpu": True, "gpu_backend": "cuda", "device_id": g.get("id", 0), "reason": "auto_detected_nvidia"}
    return {"use_gpu": False, "gpu_backend": "cuda", "device_id": 0, "reason": "auto_cpu"}


def preflight(
    install_missing: bool = True,
    ensure_warpx: bool = True,
    requested_compute: Optional[Dict[str, Any]] = None,
) -> RuntimeReport:
    report = RuntimeReport(
        python=sys.version.split()[0],
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
    )
    gpu_info = detect_gpus()
    report.gpu = gpu_info
    report.compute_suggestion = suggest_compute(gpu_info, requested_compute)

    # Pip deps
    missing = []
    for pip_name, import_name, required in PIP_DEPS:
        present = module_available(import_name)
        report.pip[pip_name] = {"present": present, "required": required}
        if not present and required:
            missing.append(pip_name)
        elif not present:
            # optional: try to install only if install_missing and needed later, but include in missing for convenience
            missing.append(pip_name)

    if missing and install_missing:
        ok, info = pip_install(missing)
        report.actions.append({"pip_install": missing, "ok": ok, "info": info})
        for pip_name, import_name, required in PIP_DEPS:
            report.pip[pip_name]["present"] = module_available(import_name)
        if not ok:
            report.warnings.append(f"Could not auto-install Python packages ({info}).")
    elif missing:
        report.warnings.append(f"Missing Python packages: {missing}. Run with install enabled or scripts/setup_env.py --install")

    # WarpX
    wok, winfo = check_pywarpx()
    report.warpx = {"present": wok, "info": winfo}
    if ensure_warpx and not wok:
        prefer_gpu = bool(report.compute_suggestion.get("use_gpu"))
        iok, iinfo = try_install_pywarpx(auto=install_missing, prefer_gpu=prefer_gpu)
        report.warpx.update({"install_attempted": install_missing, "install_ok": iok, "install_info": iinfo})
        if not iok:
            report.warnings.append(iinfo)

    # Warn if GPU requested/detected but pywarpx may not be GPU build (can't reliably detect build type here)
    if report.compute_suggestion.get("use_gpu") and report.warpx.get("present"):
        report.warnings.append(
            "GPU compute selected/detected; ensure installed pywarpx/WarpX is built with the appropriate backend (e.g. CUDA for NVIDIA RTX 3060)."
        )

    return report
