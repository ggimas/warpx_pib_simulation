#!/usr/bin/env python3
"""Entry point to configure and run the warpx_pib_simulation simulation.

Performs runtime environment checks and adapts compute settings to the local
machine (e.g. CPU laptop vs NVIDIA GPU desktop). Missing Python dependencies can
be installed automatically as needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root without installation
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.config import load_config
from sim.picmi_sim import build_field_controller, build_simulation, run_simulation
from sim.runtime_env import preflight


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config/default_sim.yaml", help="Path to YAML/JSON config")
    p.add_argument("--schedule", default=None, help="Override field schedule JSON path")
    p.add_argument("--control", default=None, help="Override live control JSON path")
    p.add_argument("--run-settings", default="control/run_settings.json", help="Path to launch-time run settings JSON (GPU/compute)")
    p.add_argument("--steps", type=int, default=None, help="Override max simulation steps")
    p.add_argument("--gpu", action="store_true", help="Request GPU acceleration for this run")
    p.add_argument("--cpu", action="store_true", help="Force CPU for this run")
    p.add_argument("--auto-compute", action="store_true", default=False, help="Adapt compute (GPU/CPU) to detected local hardware when not explicitly forced")
    p.add_argument("--auto-setup", dest="auto_setup", action="store_true", default=True, help="Run runtime environment preflight before launching (default)")
    p.add_argument("--no-auto-setup", dest="auto_setup", action="store_false", help="Skip runtime environment preflight")
    p.add_argument("--auto-install", dest="auto_install", action="store_true", default=True, help="Install missing Python dependencies as needed during preflight (default)")
    p.add_argument("--no-auto-install", dest="auto_install", action="store_false", help="Do not install dependencies during preflight")
    p.add_argument("--dry-run", action="store_true", help="Validate and print setup without running WarpX")
    p.add_argument("--print-config", action="store_true", help="Print merged config JSON")
    p.add_argument("--print-env", action="store_true", help="Print runtime environment report JSON")
    return p.parse_args()


def _load_run_settings(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _apply_compute_settings(cfg: dict, run_settings: dict, force_gpu: bool = False, force_cpu: bool = False) -> None:
    sim = cfg.setdefault("simulation", {})
    compute = dict(sim.get("compute") or {})
    rs_compute = (run_settings.get("compute") or {}) if isinstance(run_settings, dict) else {}
    if isinstance(rs_compute, dict):
        compute.update({k: v for k, v in rs_compute.items() if v is not None})
    if force_gpu:
        compute["use_gpu"] = True
    if force_cpu:
        compute["use_gpu"] = False
    compute.setdefault("use_gpu", False)
    compute.setdefault("gpu_backend", "cuda")
    compute.setdefault("device_id", 0)
    compute.setdefault("mpi_ranks", 1)
    compute.setdefault("omp_threads", 1)
    sim["compute"] = compute


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    if args.schedule:
        cfg.setdefault("control", {})["schedule_file"] = args.schedule
    if args.control:
        cfg.setdefault("control", {})["control_file"] = args.control
    if args.steps is not None:
        cfg.setdefault("simulation", {})["max_steps"] = args.steps

    run_settings = _load_run_settings(args.run_settings)
    _apply_compute_settings(cfg, run_settings, force_gpu=bool(args.gpu), force_cpu=bool(args.cpu))

    env_report = None
    if args.auto_setup:
        requested = cfg.get("simulation", {}).get("compute", {})
        # If auto-compute, let preflight suggest based on hardware unless explicitly forced
        req_for_detect = dict(requested)
        if args.auto_compute and not args.gpu and not args.cpu:
            req_for_detect["use_gpu"] = None  # auto
        env_report = preflight(
            install_missing=bool(args.auto_install),
            ensure_warpx=not bool(args.dry_run),
            requested_compute=req_for_detect,
        )
        if args.auto_compute and not args.gpu and not args.cpu:
            suggestion = env_report.compute_suggestion or {}
            compute = cfg.setdefault("simulation", {}).setdefault("compute", {})
            compute["use_gpu"] = bool(suggestion.get("use_gpu", compute.get("use_gpu", False)))
            compute["gpu_backend"] = suggestion.get("gpu_backend", compute.get("gpu_backend", "cuda"))
            compute["device_id"] = suggestion.get("device_id", compute.get("device_id", 0))
            compute["auto_reason"] = suggestion.get("reason", "")
        for w in (env_report.warnings or []):
            print(f"[env] warning: {w}", file=sys.stderr)

    if args.print_env and env_report is not None:
        print(json.dumps(env_report.to_dict(), indent=2))

    if args.print_config:
        print(json.dumps(cfg, indent=2))

    controller = build_field_controller(cfg)

    if args.dry_run:
        compute = cfg.get("simulation", {}).get("compute", {})
        print("Dry run: configuration loaded successfully.")
        print(f"  title: {cfg.get('simulation', {}).get('title')}")
        print(f"  max_steps: {cfg.get('simulation', {}).get('max_steps')}")
        d = cfg.get("domain", {})
        print(f"  domain: x=[{d.get('xmin')},{d.get('xmax')}] y=[{d.get('ymin')},{d.get('ymax')}] z=[{d.get('zmin')},{d.get('zmax')}]")
        print(f"  cells: nx={d.get('nx')} ny={d.get('ny')} nz={d.get('nz')}")
        print(f"  solver: {cfg.get('solver', {}).get('type')}")
        print(f"  species: {[p.get('name') for p in cfg.get('particles', [])]}")
        print(f"  compute: use_gpu={compute.get('use_gpu')} backend={compute.get('gpu_backend')} device_id={compute.get('device_id')} hint={compute.get('gpu_name_hint','')} reason={compute.get('auto_reason','')}")
        print(f"  run_settings: {args.run_settings}")
        if env_report is not None:
            g = env_report.gpu or {}
            print(f"  detected_gpus: nvidia={len(g.get('nvidia', []))} amd_rocm={len(g.get('amd', []))} preferred={g.get('preferred')}")
        print(f"  schedule: {controller.schedule_file} (events={len(controller._schedule.get('events', []))})")
        print(f"  control: {controller.control_file} (live={'on' if controller.enable_live_control else 'off'})")
        print(f"  diagnostics: {cfg.get('diagnostics', {}).get('diag_dir')}")
        print("\nTo run the simulation, install pywarpx/WarpX and re-run without --dry-run.")
        print("GPU mode requires a WarpX/pywarpx build with CUDA (or selected backend) support.")
        return 0

    # Real run
    try:
        sim = build_simulation(cfg, controller=controller)
    except Exception as e:
        print(f"Failed to build simulation: {e}", file=sys.stderr)
        return 2

    max_steps = int(cfg.get("simulation", {}).get("max_steps", 100))
    print(f"Starting simulation for {max_steps} steps...")
    sim.step(max_steps)
    try:
        sim.finalize()
    except Exception:
        pass
    print("Simulation completed.")
    print(f"Diagnostics: {cfg.get('diagnostics', {}).get('diag_dir')}")
    print(f"Field control log: {cfg.get('control', {}).get('log_csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
