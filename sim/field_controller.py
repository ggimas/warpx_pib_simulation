"""Runtime field intensity control via schedule and live control files."""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class EffectiveFields:
    step: int
    time: float
    E_scale: float
    B_scale: float
    components: Dict[str, float] = field(default_factory=dict)
    source: str = "schedule"


class FieldController:
    """Merges scheduled and live-control field intensities and logs them.

    The controller is designed to be called from WarpX callbacks (e.g.
    `beforestep` or `loadExternalFields`). It computes effective scales and, if
    a simulation/extension hook is provided, attempts to apply them.
    """

    def __init__(
        self,
        control_file: str | Path,
        schedule_file: str | Path | None = None,
        log_csv: str | Path | None = None,
        enable_live_control: bool = True,
        update_interval_steps: int = 1,
        baseline: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.control_file = Path(control_file)
        self.schedule_file = Path(schedule_file) if schedule_file else None
        self.log_csv = Path(log_csv) if log_csv else None
        self.enable_live_control = enable_live_control
        self.update_interval_steps = max(1, int(update_interval_steps))
        self.baseline = baseline or {"E0": {}, "B0": {}}

        self._schedule: Dict[str, Any] = {"mode": "step", "events": []}
        self._control: Dict[str, Any] = {}
        self._last_read_mtime: Dict[str, float] = {}
        self._logged_header = False
        self._last_effective: Optional[EffectiveFields] = None

        self.reload_schedule(force=True)
        self.reload_control(force=True)

    # --- file loading -----------------------------------------------------
    def _mtime(self, path: Path) -> float:
        try:
            return path.stat().st_mtime
        except FileNotFoundError:
            return -1.0

    def reload_schedule(self, force: bool = False) -> None:
        if not self.schedule_file:
            return
        m = self._mtime(self.schedule_file)
        if not force and m == self._last_read_mtime.get(str(self.schedule_file)):
            return
        self._last_read_mtime[str(self.schedule_file)] = m
        if m < 0:
            self._schedule = {"mode": "step", "events": []}
            return
        try:
            with self.schedule_file.open("r", encoding="utf-8") as f:
                data = json.load(f) or {}
            if isinstance(data, dict):
                data.setdefault("mode", "step")
                data.setdefault("events", [])
                self._schedule = data
        except Exception:
            # Keep previous schedule on parse/read errors to avoid breaking the run
            pass

    def reload_control(self, force: bool = False) -> None:
        if not self.enable_live_control:
            return
        m = self._mtime(self.control_file)
        if not force and m == self._last_read_mtime.get(str(self.control_file)):
            return
        self._last_read_mtime[str(self.control_file)] = m
        if m < 0:
            self._control = {}
            return
        try:
            with self.control_file.open("r", encoding="utf-8") as f:
                data = json.load(f) or {}
            if isinstance(data, dict):
                self._control = data
        except Exception:
            pass

    # --- computation ------------------------------------------------------
    def _schedule_scales(self, step: int, sim_time: float) -> Dict[str, Any]:
        events: List[Dict[str, Any]] = list(self._schedule.get("events", []) or [])
        mode = str(self._schedule.get("mode", "step")).lower()
        key = "time" if mode == "time" else "step"
        x = sim_time if mode == "time" else step

        active: Optional[Dict[str, Any]] = None
        for ev in sorted(events, key=lambda e: float(e.get(key, -math.inf))):
            if float(ev.get(key, -math.inf)) <= float(x):
                active = ev
            else:
                break
        if not active:
            return {"E_scale": 1.0, "B_scale": 1.0, "components": {}, "source": "schedule(default)"}
        out = {
            "E_scale": float(active.get("E_scale", 1.0)),
            "B_scale": float(active.get("B_scale", 1.0)),
            "components": dict(active.get("components", {}) or {}),
            "source": f"schedule({key}={active.get(key)})",
        }
        return out

    def effective(self, step: int, sim_time: float) -> EffectiveFields:
        self.reload_schedule()
        self.reload_control()
        base = self._schedule_scales(step, sim_time)

        E_scale = float(base["E_scale"])
        B_scale = float(base["B_scale"])
        components = dict(base.get("components", {}))
        source = str(base.get("source", "schedule"))

        if self.enable_live_control and self._control.get("enabled", True):
            if "E_scale" in self._control:
                E_scale = float(self._control["E_scale"])
                source = "live+schedule"
            if "B_scale" in self._control:
                B_scale = float(self._control["B_scale"])
                source = "live+schedule"
            c = self._control.get("components")
            if isinstance(c, dict):
                components.update({k: float(v) for k, v in c.items()})
            if self._control.get("source"):
                source = f"live({self._control.get('source')})"

        eff = EffectiveFields(
            step=step,
            time=sim_time,
            E_scale=E_scale,
            B_scale=B_scale,
            components=components,
            source=source,
        )
        self._last_effective = eff
        return eff

    # --- logging / application -------------------------------------------
    def log(self, eff: EffectiveFields) -> None:
        if not self.log_csv:
            return
        self.log_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.log_csv.exists() or not self._logged_header
        with self.log_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["step", "time", "E_scale", "B_scale", "source", "components_json"],
            )
            if write_header:
                w.writeheader()
                self._logged_header = True
            w.writerow(
                {
                    "step": eff.step,
                    "time": f"{eff.time:.12e}",
                    "E_scale": f"{eff.E_scale:.12e}",
                    "B_scale": f"{eff.B_scale:.12e}",
                    "source": eff.source,
                    "components_json": json.dumps(eff.components, sort_keys=True),
                }
            )

    def apply(self, sim: Any, step: int, sim_time: float) -> EffectiveFields:
        """Compute, log, and (best-effort) apply field intensities.

        Actual runtime modification depends on the installed WarpX/PICMI
        capabilities. This method stores effective values and exposes hooks for
        an installation-specific implementation.
        """
        eff = self.effective(step, sim_time)
        self.log(eff)

        # Best-effort hook: users/projects can monkey-patch or extend this class
        # to set external/applied fields on `sim.extension` or `sim.fields`.
        # Common patterns (version-dependent):
        #   - write into sim.fields.get("Bfield_fp_external", ...) MultiFabs
        #   - use parser-backed external field parameters
        #   - adjust custom applied-field storage used by callbacks
        try:
            self._apply_to_sim(sim, eff)
        except Exception:
            # Do not fail the simulation due to a control-apply mismatch;
            # effective values are still logged for analysis.
            pass
        return eff

    def _apply_to_sim(self, sim: Any, eff: EffectiveFields) -> None:
        """Best-effort runtime application hook.

        Attempts to update known controllable parameters for applied/external
        field implementations (e.g. AnalyticAppliedField expressions referencing
        `tst_E_scale`/`tst_B_scale` in parser constants). Actual effect depends
        on the installed WarpX/PICMI build and when/how fields are evaluated.
        """
        # Try to update parser constants used by analytic applied-field expressions.
        for modname in ("pywarpx", "pywarpx.my_constants"):
            try:
                mod = __import__(modname, fromlist=["*"])
                target = getattr(mod, "my_constants", mod)
                if hasattr(target, "tst_E_scale") or modname.endswith("my_constants"):
                    setattr(target, "tst_E_scale", float(eff.E_scale))
                    setattr(target, "tst_B_scale", float(eff.B_scale))
            except Exception:
                pass
        try:
            from pywarpx import my_constants  # type: ignore
            my_constants.tst_E_scale = float(eff.E_scale)
            my_constants.tst_B_scale = float(eff.B_scale)
        except Exception:
            pass

        # Best-effort: update stored applied-field object parameters if present.
        try:
            applied = getattr(sim, "applied_fields", None) or []
            if applied:
                af = applied[0]
                ud = getattr(af, "user_defined_kw", None)
                if isinstance(ud, dict):
                    ud["tst_E_scale"] = float(eff.E_scale)
                    ud["tst_B_scale"] = float(eff.B_scale)
                for k, v in (("tst_E_scale", eff.E_scale), ("tst_B_scale", eff.B_scale)):
                    try:
                        setattr(af, k, float(v))
                    except Exception:
                        pass
        except Exception:
            pass

    @property
    def last_effective(self) -> Optional[EffectiveFields]:
        return self._last_effective
