# warpx_pib_simulation — particle-in-a-box simulation with WarpX

`pib` stands for **particle in a box**: charged particles confined to a finite
3D domain.

A small, self-contained [WarpX](https://ecp-warpx.github.io/) PIC
(particle-in-cell) workspace. It builds a 3D electromagnetic simulation from a
YAML/JSON config, lets you change the applied E/B field intensities at runtime
(scheduled, or live from a web UI), and records diagnostics and plots.

> **Status: work in progress.** This is a learning and prototyping scaffold, not
> a validated physics code. The PICMI setup and control flow are implemented;
> behaviour should be checked against the WarpX version you install.

## Features

- 3D Cartesian finite-domain PIC with configurable bounds, resolution and
  per-face field/particle boundary conditions.
- Electromagnetic (FDTD/Yee) solver by default; electrostatic selectable.
- One or more charged species with configurable charge, mass, density, thermal
  spread and initial region.
- Runtime control of applied E/B field intensity:
  - a time/step-based schedule loaded from JSON, and
  - live overrides from a small Flask web UI or by editing a JSON file.
- Diagnostics written through WarpX (openPMD/plotfile) plus a CSV log of the
  effective field scales at each step.
- Post-processing: line profiles, 2D slice heatmaps and quiver plots from
  `matplotlib`, reading openPMD/`yt` diagnostics.
- Runtime preflight that detects the local machine's GPU/CPU and can install
  missing Python dependencies.

## Project layout

```
.
├── config/
│   ├── default_sim.yaml           # default 3D simulation
│   ├── laptop_tuned.yaml          # smaller, faster CPU example
│   ├── field_schedule.json        # example time/step field schedule
│   ├── field_schedule_laptop.json # schedule matching the laptop example
│   └── field_schedule_test.json   # short schedule for smoke tests
├── control/
│   ├── control.json               # live field overrides
│   └── run_settings.json          # launch-time compute settings
├── docs/
│   ├── DESIGN.md                  # design notes and architecture
│   └── FUTURE_IMPROVEMENTS.md     # unscheduled ideas
├── scripts/
│   ├── run_sim.py                 # main entry point
│   ├── setup_env.py               # dependency/diagnostic check
│   └── visualize.py               # post-processing
├── sim/
│   ├── config.py                  # config loading and validation
│   ├── field_controller.py        # schedule + live field control
│   ├── picmi_sim.py               # PICMI simulation definition
│   └── runtime_env.py             # local hardware/dependency detection
├── ui/
│   ├── app.py                     # Flask control UI
│   └── templates/index.html
├── outputs/                       # generated; only .gitkeep is tracked
│   ├── diagnostics/
│   ├── figures/
│   └── logs/
└── requirements.txt
```

## Requirements

### Core simulation

- Python 3.10+
- [WarpX](https://warpx.readthedocs.io/en/latest/install/users.html) with Python
  bindings (`pywarpx`) and PICMI support
- `numpy`, `pyyaml`

### UI and visualization (optional)

- `flask` (web control UI)
- `matplotlib` (visualization)
- `openpmd-api` and/or `yt` (reading WarpX/openPMD or plotfile diagnostics)

## Setup

`scripts/run_sim.py` runs a runtime preflight by default. It checks local
dependencies and detected hardware, can install missing Python dependencies with
`pip`, and can adapt compute settings to the machine (`--auto-compute`). Work
that is already satisfied is skipped.

```bash
# Check and adapt this machine without installing anything
python scripts/run_sim.py --dry-run --auto-compute --no-auto-install

# Normal run: preflight, install missing pip deps, adapt compute
python scripts/run_sim.py --auto-compute
```

Flags: `--no-auto-setup`, `--no-auto-install`, `--auto-compute`, `--gpu`,
`--cpu`, `--print-env`.

### Check or install dependencies

```bash
# Report what is present
python scripts/setup_env.py

# Install missing pip packages; attempt conda/mamba for WarpX if available
python scripts/setup_env.py --install
```

`pywarpx` is normally not pip-installable. Install WarpX from conda-forge or
build it from source:

```bash
conda create -n warpx -c conda-forge \
  warpx pywarpx openpmd-api yt matplotlib flask pyyaml numpy
conda activate warpx
```

For a source build, follow the
[official instructions](https://warpx.readthedocs.io/en/latest/install/cmake.html)
and enable `-DWarpX_PYTHON=ON`. For GPU execution, use a WarpX build with the
matching backend (`cuda`, `hip`, or `sycl`).

If you only need the Python helpers:

```bash
pip install -r requirements.txt
```

`pywarpx`/`warpx` must still be installed separately.

## Running the simulation

```bash
python scripts/run_sim.py --config config/default_sim.yaml \
  --schedule config/field_schedule.json \
  --control control/control.json \
  --run-settings control/run_settings.json
```

A smaller example (modest grid and particle count, crossed E/B, short
schedule), useful on CPU-only machines:

```bash
python scripts/run_sim.py --config config/laptop_tuned.yaml \
  --auto-compute --no-auto-install
python scripts/visualize.py --diag outputs/diagnostics --out outputs/figures
```

Useful options:

| Option | Meaning |
|---|---|
| `--steps N` | Override the configured number of steps |
| `--run-settings PATH` | Launch-time compute settings (GPU/CPU, backend, device) |
| `--gpu` / `--cpu` | Force GPU or CPU for this run |
| `--auto-compute` | Pick GPU/CPU from detected hardware unless forced |
| `--dry-run` | Validate and print the planned setup without importing WarpX |
| `--print-config` | Print the merged configuration |
| `--print-env` | Print the detected environment report |

Outputs are written under `outputs/`:

- `outputs/diagnostics/` — WarpX field/particle diagnostics
- `outputs/figures/` — generated plots
- `outputs/logs/field_control.csv` — applied field intensities over time
- `outputs/logs/ui_run_*.log` — full run logs started from the UI

## Configuration

`config/default_sim.yaml` and `config/laptop_tuned.yaml` define the simulation.
The main sections are:

- `simulation` — title, `max_steps`, and launch-time `compute` settings.
- `domain` — bounds, grid resolution, and per-face field/particle boundaries.
- `solver` — `electromagnetic` (FDTD/Yee) or `electrostatic`, plus `cfl`.
- `particles` — species charge, mass, density, distribution and region.
- `fields` — baseline applied `E0`/`B0` and global `E_scale`/`B_scale`.
- `control` — live-control and schedule file paths, update interval, log CSV.
- `diagnostics` — field and particle output intervals, directory and format.

Compute settings are launch-time only: a GPU cannot be enabled mid-run, and the
selected backend must match the WarpX build.

## Web UI

Run the UI in the same Python environment as the simulation, so it can launch
runs and visualization:

```bash
python ui/app.py --control control/control.json \
  --run-settings control/run_settings.json \
  --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`.

- **Compute settings (start-time):** choose CPU or GPU, backend and device. The
  UI writes `control/run_settings.json`, which `run_sim.py` reads at launch.
- **Live field control (runtime):** adjust E/B intensity scales and component
  multipliers. The UI writes `control/control.json`, which the run reads and
  logs while stepping.
- **Run and visualize:** start `scripts/run_sim.py` in the background with a
  selected config, then automatically run `scripts/visualize.py`. Run status,
  log tail and generated figures are shown in the UI.

The simulation and visualization can still be run from a terminal.

## Scheduled field changes

`config/field_schedule.json` defines step- or time-based field intensity values:

```json
{
  "mode": "step",
  "events": [
    {"step": 0,   "E_scale": 1.0, "B_scale": 1.0},
    {"step": 200, "E_scale": 1.5, "B_scale": 0.8},
    {"step": 500, "E_scale": 0.5, "B_scale": 1.2}
  ]
}
```

`run_sim.py` merges the schedule with live control; live control takes
precedence when enabled.

## Visualization

After a run has produced diagnostics:

```bash
python scripts/visualize.py --diag outputs/diagnostics --out outputs/figures
```

Outputs include:

- line profiles of `|E|` and `|B|` along domain axes and centrelines,
- 2D slice heatmaps of field magnitude, and
- quiver plots of the field vectors on a slice.

The available plots depend on the diagnostic data and the installed readers
(`openpmd-api`, `yt`, or plotfile access).

## Design

See [docs/DESIGN.md](docs/DESIGN.md) for the simulation choices (domain,
species, solver, field control, diagnostics and visualization), and
[docs/FUTURE_IMPROVEMENTS.md](docs/FUTURE_IMPROVEMENTS.md) for ideas that are
not scheduled.

## Status and limitations

- Work in progress; behaviour and file formats can change.
- This is a familiarization scaffold. Validate it against the installed WarpX
  version, because PICMI API details vary across releases.
- Particle–particle interaction is represented in the standard PIC sense via
  self-consistent fields. Explicit collision modules can be added if a scenario
  needs them.
- The runtime field-control layer isolates version-specific WarpX calls so it
  can be adapted to a given installation.
- The UI is intentionally minimal and file-based, so the simulation process is
  not coupled to the web server.
- No warranty; use at your own risk.

## License

No license has been chosen yet; all rights are reserved for now.
