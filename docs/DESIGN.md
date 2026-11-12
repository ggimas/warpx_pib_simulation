# Design: 3D Charged-Particle Simulation in WarpX

## Goals

1. Simulate a population of charged particles in a **3D finite-size space**.
2. Include **electric and magnetic fields** and model:
   - particle interaction with fields (Lorentz force / PIC push), and
   - particle–particle interaction in the PIC sense via self-consistent fields
     (and optional collision operators if needed later).
3. Allow users to **change field intensity** from:
   - a **UI** (live control), and/or
   - **scheduled values in files**.
4. **Record and save results** to disk.
5. Provide **multiple visualizations of aggregate field intensity** (e.g. line
   profiles, quiver/vector plots, magnitude slices).

## Simulation model

### Domain and grid
- **Geometry:** 3D Cartesian finite domain (`picmi.Cartesian3DGrid`).
- **Bounds:** finite `[xmin,xmax] × [ymin,ymax] × [zmin,zmax]` (configurable).
- **Boundaries:** configurable per-face for fields and particles (e.g.
  absorbing/open or reflecting for particles, PEC/open/PML for fields depending
  on solver). Defaults chosen for a bounded box experiment.
- **Resolution:** configurable `nx, ny, nz`.

### Solver
- **Electromagnetic (FDTD/Yee)** by default to evolve E/B and support EM
  particle-field coupling; configuration allows switching to electrostatic where
  appropriate for the experiment.
- Particle shape/order and time step set from config/CFL as applicable.

### Particles
- One or more charged species (default: electrons; configurable to add ions with
  opposite charge/mass and initial neutrality).
- Initial distributions: uniform/random in a subregion with configurable thermal
  velocity/momentum spread and density/particle count.
- Finite domain implies particles may reach boundaries; boundary behavior is
  explicit in config (absorb/reflect).

### Interactions
- **Particle–field:** standard PIC cycle (gather → push → deposit → field
  solve).
- **Particle–particle:** in PIC, mediated by self-consistent grid fields. For
  experiments requiring short-range/collisional effects, WarpX collision modules
  (e.g. Monte Carlo collisions) can be added as an extension; the scaffold keeps
  this pluggable.

## Field intensity control

Two sources, merged with defined precedence:

1. **Scheduled values (file):** `config/field_schedule.json` lists events keyed by
   simulation step or time with target `E_scale` and `B_scale` (and optionally
   per-component scales). Loaded at startup; the controller interpolates or steps
   to the active values.
2. **Live UI/manual control (file):** `control/control.json` holds current
   overrides written by `ui/app.py` or by hand. Read periodically from a WarpX
   Python callback (e.g. `beforestep`/`loadExternalFields`/`afterstep` as
   appropriate) so changes take effect during the run.

**Precedence:** live control overrides the schedule when present/enabled; the
controller logs the effective intensities to `outputs/logs/field_control.csv`.

**Application mechanism:** applied/external background fields are defined with a
baseline amplitude and scaled by controller-computed factors. Implementation uses
WarpX Python callbacks to update field values each step (via external/applied
field interfaces available in the installed WarpX version) so intensity changes
are reflected in subsequent particle pushes/field evolution.

> Note: exact PICMI/pywarpx APIs for runtime-modifiable applied fields can vary
> by WarpX release; `sim/field_controller.py` isolates this logic so it can be
> adapted to the local installation (e.g. `loadExternalFields`, parser-backed
> parameters, or direct field MultiFab updates where safe).

## Data recording

- **WarpX diagnostics:** field and particle data written at configured intervals
  to `outputs/diagnostics/` (openPMD and/or plotfile format) for post-processing.
- **Reduced/control logs:** `outputs/logs/field_control.csv` records
  step/time and effective E/B scales (and derived aggregate intensities) for
  traceability of user/schedule-driven changes.
- **Run metadata:** effective config snapshot saved alongside outputs.

## Visualization

`scripts/visualize.py` reads saved diagnostics and produces multiple aggregate
field-intensity views saved to `outputs/figures/`:

- **Line profiles:** |E| and |B| along selected axes/centerlines through the
  domain (aggregate intensity vs position).
- **Slice heatmaps:** 2D slices of |E|, |B| (magnitude) at chosen planes.
- **Quiver/vector plots:** vector field arrows of E and/or B on a 2D slice to
  show direction and relative intensity.

Backends: `matplotlib` (required) with data read via `openpmd-api`, `yt`, or
WarpX plotfile utilities depending on what is installed.

## UI

- Minimal **Flask** web app (`ui/app.py`) serving a single page with sliders/
  inputs for E and B intensity scales and an optional schedule upload/edit.
- Writes `control/control.json`; no direct in-process coupling to the
  simulation, keeping the sim robust and MPI-friendly.
- Intended to run in a separate process/terminal from the simulation.

## Extensibility

- Add species/collisions/lasers by extending `sim/picmi_sim.py`.
- Swap field-control strategy inside `FieldController.apply(...)`.
- Add visualization types (streamlines, 3D volume, animations) in
  `scripts/visualize.py`.
