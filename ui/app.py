#!/usr/bin/env python3
"""Minimal web UI for live field control and launch-time compute settings.

Writes live field updates to a control JSON file (read by simulation callbacks)
and launch/compute settings to a run-settings JSON file (read at simulation
start). Run this in a separate process from the simulation.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, redirect, render_template, request, url_for


DEFAULT_CONTROL = {
    "enabled": True,
    "source": "ui",
    "E_scale": 1.0,
    "B_scale": 1.0,
    "components": {"Ex": 1.0, "Ey": 1.0, "Ez": 1.0, "Bx": 1.0, "By": 1.0, "Bz": 1.0},
}

DEFAULT_RUN_SETTINGS = {
    "compute": {
        "use_gpu": False,
        "gpu_backend": "cuda",
        "device_id": 0,
        "gpu_name_hint": "NVIDIA GeForce RTX 3060",
        "mpi_ranks": 1,
        "omp_threads": 1,
    },
    "notes": "Launch-time compute settings. GPU requires a WarpX/pywarpx build with CUDA (or selected backend) support.",
}


def _read_json(path: Path, default: dict) -> dict:
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f) or {}
            if isinstance(data, dict):
                merged = json.loads(json.dumps(default))
                # shallow merge + merge compute
                for k, v in data.items():
                    if isinstance(v, dict) and isinstance(merged.get(k), dict):
                        merged[k].update(v)
                    else:
                        merged[k] = v
                return merged
        except Exception:
            pass
    return json.loads(json.dumps(default))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def create_app(control_path: Path, run_settings_path: Path) -> Flask:
    app = Flask(__name__)

    def read_control():
        return _read_json(control_path, DEFAULT_CONTROL)

    def read_run_settings():
        return _read_json(run_settings_path, DEFAULT_RUN_SETTINGS)

    @app.get("/")
    def index():
        ctrl = read_control()
        run_settings = read_run_settings()
        return render_template(
            "index.html",
            ctrl=ctrl,
            run_settings=run_settings,
            control_path=str(control_path),
            run_settings_path=str(run_settings_path),
        )

    @app.post("/update")
    def update():
        ctrl = read_control()
        run_settings = read_run_settings()

        def fval(name, default):
            try:
                return float(request.form.get(name, default))
            except Exception:
                return float(default)

        def ival(name, default):
            try:
                return int(request.form.get(name, default))
            except Exception:
                return int(default)

        # Live field control
        ctrl["enabled"] = request.form.get("enabled") == "on"
        ctrl["source"] = "ui"
        ctrl["updated_at"] = datetime.now(timezone.utc).isoformat()
        ctrl["E_scale"] = fval("E_scale", ctrl.get("E_scale", 1.0))
        ctrl["B_scale"] = fval("B_scale", ctrl.get("B_scale", 1.0))
        comps = ctrl.get("components") or {}
        if not isinstance(comps, dict):
            comps = {}
        for k in ["Ex", "Ey", "Ez", "Bx", "By", "Bz"]:
            comps[k] = fval(k, comps.get(k, 1.0))
        ctrl["components"] = comps
        ctrl["notes"] = request.form.get("notes", "")

        # Launch-time compute settings
        compute = run_settings.get("compute") or {}
        if not isinstance(compute, dict):
            compute = {}
        compute["use_gpu"] = request.form.get("use_gpu") == "on"
        compute["gpu_backend"] = request.form.get("gpu_backend", compute.get("gpu_backend", "cuda"))
        compute["device_id"] = ival("device_id", compute.get("device_id", 0))
        compute["gpu_name_hint"] = request.form.get("gpu_name_hint", compute.get("gpu_name_hint", "NVIDIA GeForce RTX 3060"))
        compute["mpi_ranks"] = max(1, ival("mpi_ranks", compute.get("mpi_ranks", 1)))
        compute["omp_threads"] = max(1, ival("omp_threads", compute.get("omp_threads", 1)))
        run_settings["compute"] = compute
        run_settings["source"] = "ui"
        run_settings["updated_at"] = datetime.now(timezone.utc).isoformat()
        run_settings["notes"] = request.form.get("run_notes", run_settings.get("notes", ""))

        _write_json(control_path, ctrl)
        _write_json(run_settings_path, run_settings)
        return redirect(url_for("index"))

    return app


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", default="control/control.json", help="Path to live control JSON file")
    p.add_argument("--run-settings", default="control/run_settings.json", help="Path to launch-time run settings JSON file")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    app = create_app(Path(args.control), Path(args.run_settings))
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
