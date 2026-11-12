#!/usr/bin/env python3
"""Minimal web UI for live field control, launch settings, and running sims.

- Writes live field updates to a control JSON file (read by simulation callbacks)
- Writes launch/compute settings to a run-settings JSON file (read at simulation start)
- Can start a simulation run and optionally generate visualizations after completion

Run this in the same Python environment as the simulation tools for best results.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Flask, jsonify, redirect, render_template, request, url_for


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


def _tail_file(path: Path, max_lines: int = 60) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return "".join(deque(f, maxlen=max_lines))
    except Exception:
        return ""


class JobManager:
    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.lock = threading.Lock()
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle|running|success|error
            "phase": None,
            "pid": None,
            "returncode": None,
            "started_at": None,
            "finished_at": None,
            "command": None,
            "visualize_command": None,
            "config": None,
            "diag_dir": None,
            "figures_dir": None,
            "log_file": None,
            "log_tail": "",
            "error": None,
        }

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            snap = json.loads(json.dumps(self.state))
        log_file = snap.get("log_file")
        if log_file:
            snap["log_tail"] = _tail_file(Path(log_file), max_lines=80)
        return snap

    def _set(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)

    def start(self, params: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if self.state.get("status") == "running":
                return {"ok": False, "error": "A simulation is already running."}
            self.state.update({
                "status": "running",
                "phase": "simulation",
                "pid": None,
                "returncode": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "command": None,
                "visualize_command": None,
                "config": params.get("config"),
                "diag_dir": params.get("diag_dir"),
                "figures_dir": params.get("figures_dir"),
                "log_file": params.get("log_file"),
                "log_tail": "",
                "error": None,
            })

        thread = threading.Thread(target=self._run_job, args=(params,), daemon=True)
        thread.start()
        return {"ok": True}

    def _run_job(self, params: Dict[str, Any]) -> None:
        log_file = Path(params["log_file"])
        log_file.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.setdefault("MPLBACKEND", "Agg")

        sim_cmd: List[str] = params["sim_cmd"]
        viz_cmd: Optional[List[str]] = params.get("viz_cmd")
        self._set(command=sim_cmd, visualize_command=viz_cmd)

        try:
            with log_file.open("w", encoding="utf-8") as lf:
                lf.write(f"[ui] started {datetime.now(timezone.utc).isoformat()}\n")
                lf.write("[ui] simulation command: " + " ".join(sim_cmd) + "\n\n")
                lf.flush()

                proc = subprocess.Popen(
                    sim_cmd,
                    cwd=str(self.repo_root),
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    env=env,
                    text=True,
                )
                self._set(pid=proc.pid)
                rc = proc.wait()
                self._set(returncode=rc)

                if rc != 0:
                    self._set(status="error", phase="simulation", finished_at=datetime.now(timezone.utc).isoformat(),
                              error=f"Simulation failed with exit code {rc}")
                    return

                if viz_cmd:
                    self._set(phase="visualization")
                    lf.write("\n[ui] visualization command: " + " ".join(viz_cmd) + "\n")
                    lf.flush()
                    proc2 = subprocess.Popen(
                        viz_cmd,
                        cwd=str(self.repo_root),
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                        text=True,
                    )
                    rc2 = proc2.wait()
                    if rc2 != 0:
                        self._set(status="error", phase="visualization", finished_at=datetime.now(timezone.utc).isoformat(),
                                  error=f"Visualization failed with exit code {rc2}")
                        return

            self._set(status="success", phase="done", finished_at=datetime.now(timezone.utc).isoformat(), error=None)
        except Exception as e:
            self._set(status="error", finished_at=datetime.now(timezone.utc).isoformat(), error=str(e))


def create_app(control_path: Path, run_settings_path: Path, repo_root: Path) -> Flask:
    app = Flask(__name__)
    jobs = JobManager(repo_root)

    def read_control():
        return _read_json(control_path, DEFAULT_CONTROL)

    def read_run_settings():
        return _read_json(run_settings_path, DEFAULT_RUN_SETTINGS)

    @app.get("/")
    def index():
        ctrl = read_control()
        run_settings = read_run_settings()
        job = jobs.snapshot()
        return render_template(
            "index.html",
            ctrl=ctrl,
            run_settings=run_settings,
            control_path=str(control_path),
            run_settings_path=str(run_settings_path),
            job=job,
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

    @app.post("/run")
    def run_simulation():
        config = (request.form.get("config_path") or "config/laptop_tuned.yaml").strip()
        schedule = (request.form.get("schedule_path") or "").strip()
        control = (request.form.get("control_path_run") or str(control_path)).strip()
        run_settings = (request.form.get("run_settings_path_run") or str(run_settings_path)).strip()
        figures_dir = (request.form.get("figures_dir") or "outputs/figures").strip()
        visualize = request.form.get("visualize_after") == "on"
        auto_compute = request.form.get("auto_compute") == "on"
        no_auto_install = request.form.get("no_auto_install") == "on"

        # Infer diag dir from config if possible
        diag_dir = "outputs/diagnostics"
        try:
            cfg_path = (repo_root / config) if not os.path.isabs(config) else Path(config)
            if cfg_path.exists():
                import yaml  # type: ignore
                with cfg_path.open("r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
                diag_dir = (((cfg or {}).get("diagnostics") or {}).get("diag_dir")) or diag_dir
        except Exception:
            pass

        sim_cmd = [sys.executable, "scripts/run_sim.py", "--config", config, "--run-settings", run_settings]
        if schedule:
            sim_cmd += ["--schedule", schedule]
        if control:
            sim_cmd += ["--control", control]
        if auto_compute:
            sim_cmd += ["--auto-compute"]
        if no_auto_install:
            sim_cmd += ["--no-auto-install"]

        viz_cmd = None
        if visualize:
            viz_cmd = [sys.executable, "scripts/visualize.py", "--diag", diag_dir, "--out", figures_dir]

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_file = str(repo_root / "outputs" / "logs" / f"ui_run_{stamp}.log")
        result = jobs.start({
            "config": config,
            "schedule": schedule,
            "diag_dir": diag_dir,
            "figures_dir": figures_dir,
            "log_file": log_file,
            "sim_cmd": sim_cmd,
            "viz_cmd": viz_cmd,
        })
        if not result.get("ok"):
            # Simple feedback via redirect with no extra infra; status will show
            pass
        return redirect(url_for("index"))

    @app.get("/status")
    def status():
        return jsonify(jobs.snapshot())

    @app.get("/figures")
    def figures():
        fig_dir = (repo_root / "outputs" / "figures").resolve()
        items = []
        try:
            for p in sorted(fig_dir.glob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True):
                st = p.stat()
                items.append({"name": p.name, "mtime": st.st_mtime, "size": st.st_size})
        except Exception:
            items = []
        return jsonify({"figures": items[:30]})

    @app.get("/figure/<path:filename>")
    def figure(filename: str):
        # Serve generated figures (png) from outputs/figures safely
        from flask import abort, send_from_directory
        fig_dir = (repo_root / "outputs" / "figures").resolve()
        target = (fig_dir / filename).resolve()
        if fig_dir not in target.parents and target != fig_dir:
            abort(404)
        if not target.exists() or not target.is_file():
            abort(404)
        return send_from_directory(str(fig_dir), filename)

    return app


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", default="control/control.json", help="Path to live control JSON file")
    p.add_argument("--run-settings", default="control/run_settings.json", help="Path to launch-time run settings JSON file")
    p.add_argument("--repo-root", default=None, help="Repository root (defaults to parent of ui/)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    app = create_app(Path(args.control), Path(args.run_settings), repo_root)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
