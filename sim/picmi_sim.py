"""PICMI simulation definition for warpx_pib_simulation.

This module builds a 3D finite-domain WarpX simulation with charged particles
and applied E/B fields, with hooks for runtime field-intensity control.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .config import ensure_parent
from .field_controller import FieldController


def _get(cfg: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def build_field_controller(cfg: Dict[str, Any]) -> FieldController:
    control = cfg.get("control", {})
    fields = cfg.get("fields", {})
    return FieldController(
        control_file=control.get("control_file", "control/control.json"),
        schedule_file=control.get("schedule_file", "config/field_schedule.json"),
        log_csv=control.get("log_csv", "outputs/logs/field_control.csv"),
        enable_live_control=bool(control.get("enable_live_control", True)),
        update_interval_steps=int(control.get("update_interval_steps", 1)),
        baseline={"E0": fields.get("E0", {}), "B0": fields.get("B0", {})},
    )


def build_simulation(cfg: Dict[str, Any], controller: Optional[FieldController] = None):
    """Create and return a configured `pywarpx.picmi.Simulation` instance.

    Imports `pywarpx.picmi` lazily so configuration/dry-run paths can work
    without WarpX installed.
    """
    import os

    try:
        from pywarpx import picmi
    except Exception as e:
        raise RuntimeError(
            "pywarpx is not available. Install WarpX with Python bindings (e.g. "
            "conda install -c conda-forge warpx pywarpx) to run the simulation."
        ) from e

    d = cfg.get("domain", {})
    s = cfg.get("solver", {})
    sim_cfg = cfg.get("simulation", {})
    diag_cfg = cfg.get("diagnostics", {})
    fields_cfg = cfg.get("fields", {})
    compute = sim_cfg.get("compute", {}) or {}

    # Launch-time compute/GPU hints (effective only with matching WarpX build)
    if bool(compute.get("use_gpu", False)):
        device_id = compute.get("device_id", 0)
        # Hint for CUDA builds; harmless if ignored.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(device_id))

    # --- Grid -------------------------------------------------------------
    grid_kwargs = dict(
        number_of_cells=[int(d.get("nx", 32)), int(d.get("ny", 32)), int(d.get("nz", 32))],
        lower_bound=[float(d.get("xmin", -1e-3)), float(d.get("ymin", -1e-3)), float(d.get("zmin", -1e-3))],
        upper_bound=[float(d.get("xmax", 1e-3)), float(d.get("ymax", 1e-3)), float(d.get("zmax", 1e-3))],
        lower_boundary_conditions=[
            d.get("bc_fields_xmin", "periodic"),
            d.get("bc_fields_ymin", "periodic"),
            d.get("bc_fields_zmin", "open"),
        ],
        upper_boundary_conditions=[
            d.get("bc_fields_xmax", "periodic"),
            d.get("bc_fields_ymax", "periodic"),
            d.get("bc_fields_zmax", "open"),
        ],
        lower_boundary_conditions_particles=[
            d.get("bc_particles_xmin", "absorbing"),
            d.get("bc_particles_ymin", "absorbing"),
            d.get("bc_particles_zmin", "absorbing"),
        ],
        upper_boundary_conditions_particles=[
            d.get("bc_particles_xmax", "absorbing"),
            d.get("bc_particles_ymax", "absorbing"),
            d.get("bc_particles_zmax", "absorbing"),
        ],
    )
    grid = picmi.Cartesian3DGrid(**grid_kwargs)

    # --- Solver -----------------------------------------------------------
    solver_type = str(s.get("type", "electromagnetic")).lower()
    if solver_type == "electrostatic":
        solver = picmi.ElectrostaticSolver(grid=grid)
    else:
        solver = picmi.ElectromagneticSolver(
            grid=grid,
            method="Yee",
            cfl=float(s.get("cfl", 0.99)),
        )

    # --- Simulation -------------------------------------------------------
    max_steps = int(sim_cfg.get("max_steps", 100))
    sim_kwargs = dict(
        solver=solver,
        max_steps=max_steps,
        verbose=int(sim_cfg.get("verbose", 1) or 1),
        particle_shape=sim_cfg.get("particle_shape", "linear"),
        warpx_current_deposition_algo=sim_cfg.get("warpx_current_deposition_algo", "esirkepov"),
    )

    # GPU/AMReX-related runtime hints (only meaningful for GPU-enabled builds)
    if bool(compute.get("use_gpu", False)):
        # Common AMReX settings for GPU runs; ignored/unsupported params may vary.
        sim_kwargs.setdefault("warpx_amrex_the_arena_is_managed", True)
        # Vendor/backend-specific env is typically set outside; CUDA_VISIBLE_DEVICES set above.
    else:
        # Explicit CPU preference hint (harmless if unsupported)
        sim_kwargs.setdefault("warpx_amrex_the_arena_is_managed", False)

    try:
        sim = picmi.Simulation(**sim_kwargs)
    except TypeError:
        # Fallback for WarpX versions that don't accept some warpx_amrex_* kwargs
        sim_kwargs.pop("warpx_amrex_the_arena_is_managed", None)
        sim = picmi.Simulation(**sim_kwargs)

    # --- Applied fields (baseline + runtime-controllable params) ----------
    # Prefer AnalyticAppliedField with scale parameters so runtime control can
    # attempt to update parser constants / applied-field state (version-dependent).
    E0 = fields_cfg.get("E0", {}) or {}
    B0 = fields_cfg.get("B0", {}) or {}
    E_scale0 = float(fields_cfg.get("E_scale", 1.0))
    B_scale0 = float(fields_cfg.get("B_scale", 1.0))

    applied = None
    try:
        applied = picmi.AnalyticAppliedField(
            Ex_expression="tst_E_scale * tst_Ex0",
            Ey_expression="tst_E_scale * tst_Ey0",
            Ez_expression="tst_E_scale * tst_Ez0",
            Bx_expression="tst_B_scale * tst_Bx0",
            By_expression="tst_B_scale * tst_By0",
            Bz_expression="tst_B_scale * tst_Bz0",
            tst_E_scale=E_scale0,
            tst_B_scale=B_scale0,
            tst_Ex0=float(E0.get("Ex", 0.0)),
            tst_Ey0=float(E0.get("Ey", 0.0)),
            tst_Ez0=float(E0.get("Ez", 0.0)),
            tst_Bx0=float(B0.get("Bx", 0.0)),
            tst_By0=float(B0.get("By", 0.0)),
            tst_Bz0=float(B0.get("Bz", 0.0)),
        )
        sim.add_applied_field(applied)
    except Exception:
        try:
            applied = picmi.ConstantAppliedField(
                Ex=float(E0.get("Ex", 0.0)) * E_scale0,
                Ey=float(E0.get("Ey", 0.0)) * E_scale0,
                Ez=float(E0.get("Ez", 0.0)) * E_scale0,
                Bx=float(B0.get("Bx", 0.0)) * B_scale0,
                By=float(B0.get("By", 0.0)) * B_scale0,
                Bz=float(B0.get("Bz", 0.0)) * B_scale0,
            )
            sim.add_applied_field(applied)
        except Exception:
            applied = None

    # --- Particles --------------------------------------------------------
    for p in (cfg.get("particles", []) or []):
        name = p.get("name", "species")
        charge = float(p.get("charge", -1.602176634e-19))
        mass = float(p.get("mass", 9.10938356e-31))
        species = picmi.Species(
            particle_type=None,
            name=name,
            charge=charge,
            mass=mass,
            initial_distribution=picmi.UniformDistribution(
                density=float(p.get("density", 1.0e12)),
                lower_bound=[
                    float(_get(p, "region", "xmin", default=d.get("xmin", -1e-3))),
                    float(_get(p, "region", "ymin", default=d.get("ymin", -1e-3))),
                    float(_get(p, "region", "zmin", default=d.get("zmin", -1e-3))),
                ],
                upper_bound=[
                    float(_get(p, "region", "xmax", default=d.get("xmax", 1e-3))),
                    float(_get(p, "region", "ymax", default=d.get("ymax", 1e-3))),
                    float(_get(p, "region", "zmax", default=d.get("zmax", 1e-3))),
                ],
            ),
        )
        layout_kwargs = {}
        if "n_macroparticles_per_cell" in p:
            layout_kwargs["n_macroparticles_per_cell"] = int(p.get("n_macroparticles_per_cell", 1))
        elif "nparticles" in p or "n_macroparticles" in p:
            n = int(p.get("nparticles", p.get("n_macroparticles", 10000)))
            # Newer WarpX/PICMI versions may require n_macroparticles_per_cell for some layouts
            layout_kwargs["n_macroparticles"] = n
        else:
            layout_kwargs["n_macroparticles_per_cell"] = 1
        if "seed" in p:
            layout_kwargs["seed"] = int(p["seed"])
        try:
            layout = picmi.PseudoRandomLayout(**layout_kwargs)
        except Exception:
            # Fallback for versions requiring per-cell specification
            layout_kwargs.pop("n_macroparticles", None)
            layout_kwargs.pop("seed", None)
            layout_kwargs.setdefault("n_macroparticles_per_cell", int(p.get("n_macroparticles_per_cell", 1)))
            layout = picmi.PseudoRandomLayout(**layout_kwargs)
        sim.add_species(
            species,
            layout=layout,
            initialize_self_field=bool(p.get("initialize_self_field", False)),
        )

    # --- Diagnostics ------------------------------------------------------
    diag_dir = Path(diag_cfg.get("diag_dir", "outputs/diagnostics"))
    diag_dir.mkdir(parents=True, exist_ok=True)
    field_period = int(diag_cfg.get("field_intervals", 10))
    part_period = int(diag_cfg.get("particle_intervals", 50))

    try:
        field_diag = picmi.FieldDiagnostic(
            name="diag_fields",
            grid=grid,
            period=field_period,
            data_list=["E", "B", "J", "rho"],
            write_dir=str(diag_dir),
            warpx_file_prefix="diag_fields",
        )
        sim.add_diagnostic(field_diag)
    except Exception:
        pass

    try:
        part_diag = picmi.ParticleDiagnostic(
            name="diag_particles",
            period=part_period,
            species=[sp for sp in getattr(sim, "species", [])] or None,
            data_list=["position", "momentum", "weighting"],
            write_dir=str(diag_dir),
            warpx_file_prefix="diag_particles",
        )
        sim.add_diagnostic(part_diag)
    except Exception:
        pass

    # Save effective config snapshot
    try:
        meta_path = diag_dir / "run_config_snapshot.json"
        ensure_parent(meta_path)
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except Exception:
        pass

    # --- Runtime field-control callbacks ----------------------------------
    if controller is not None:
        _install_control_callbacks(sim, controller, cfg)

    # Expose for callers
    sim._tst_controller = controller  # type: ignore[attr-defined]
    sim._tst_cfg = cfg  # type: ignore[attr-defined]
    sim._tst_applied = applied  # type: ignore[attr-defined]
    return sim


def _install_control_callbacks(sim, controller: FieldController, cfg: Dict[str, Any]) -> None:
    """Register callbacks that poll control/schedule files and apply scales."""
    try:
        from pywarpx import callbacks
    except Exception:
        return

    update_interval = max(1, int(_get(cfg, "control", "update_interval_steps", default=1)))

    def _get_step_time():
        step = 0
        t = 0.0
        try:
            ext = sim.extension
            step = int(ext.warpx.getistep(0))
            t = float(ext.warpx.gett_new(0))
        except Exception:
            try:
                from pywarpx import warpx
                step = int(warpx.getistep(0))
                t = float(warpx.gett_new(0))
            except Exception:
                pass
        return step, t

    def on_beforestep():
        step, t = _get_step_time()
        if step % update_interval != 0:
            return
        eff = controller.effective(step, t)
        controller.log(eff)

    def on_afterstep():
        # Log again after step for traceability if desired
        return

    # Also try loadExternalFields to allow external-field implementations.
    def on_load_external_fields():
        step, t = _get_step_time()
        eff = controller.effective(step, t)
        # Users can extend FieldController._apply_to_sim or set external fields
        # here based on `eff` and sim.fields/sim.extension.
        try:
            controller._apply_to_sim(sim, eff)
        except Exception:
            pass

    for name, fn in (
        ("beforestep", on_beforestep),
        ("loadExternalFields", on_load_external_fields),
    ):
        try:
            callbacks.installcallback(name, fn)
        except Exception:
            try:
                # Decorator-style install helpers exist in some versions
                getattr(callbacks, f"install{name}", None)
            except Exception:
                pass


def run_simulation(cfg: Dict[str, Any]) -> None:
    controller = build_field_controller(cfg)
    sim = build_simulation(cfg, controller=controller)
    sim.step(int(cfg.get("simulation", {}).get("max_steps", 100)))
    try:
        sim.finalize()
    except Exception:
        pass
