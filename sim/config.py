"""Configuration loading helpers."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULTS: Dict[str, Any] = {
    "simulation": {"max_steps": 100, "title": "warpx_pib_simulation"},
    "domain": {},
    "solver": {"type": "electromagnetic", "cfl": 0.99},
    "particles": [],
    "fields": {"E0": {}, "B0": {}, "E_scale": 1.0, "B_scale": 1.0},
    "control": {
        "enable_live_control": True,
        "control_file": "control/control.json",
        "schedule_file": "config/field_schedule.json",
        "update_interval_steps": 1,
        "log_csv": "outputs/logs/field_control.csv",
    },
    "diagnostics": {
        "field_intervals": 10,
        "particle_intervals": 50,
        "diag_dir": "outputs/diagnostics",
        "format": "default",
    },
}


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML (or JSON) config file merged over defaults."""
    path = Path(path)
    cfg = deepcopy(DEFAULTS)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        if path.suffix.lower() in {".json"}:
            user = json.load(f) or {}
        else:
            user = yaml.safe_load(f) or {}
    if not isinstance(user, dict):
        raise ValueError("Config root must be a mapping/object")
    _deep_update(cfg, user)
    return cfg


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
