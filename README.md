# warpx_pib_simulation — particle-in-a-box simulation with WarpX

The `pib` in the name stands for **particle in a box**: charged particles
confined to a finite 3D domain.

This project is a learning and prototyping workspace for building a 3D
particle-in-cell (PIC) simulation with the [WarpX](https://ecp-warpx.github.io/)
framework.

It provides:

- A **3D finite-domain** PICMI simulation (`sim/picmi_sim.py`) with charged
  particle species, self-consistent fields, and configurable applied electric and
  magnetic fields.
- **Runtime field control** via a JSON schedule file and/or a live control file
  that can be edited by hand or through a small web UI.
- **Result recording** to disk using WarpX diagnostics (openPMD/plotfiles) and
  lightweight CSV logs of field-intensity settings.
- **Post-processing visualizations** of aggregate field intensity, including
  line profiles and quiver/vector-slice plots (`scripts/visualize.py`).

> **Environment note:** WarpX / `pywarpx` is not installed in the environment
> where this scaffold was created. The code is structured to run once WarpX is
> available (see [Setup](#setup)).

## Project layout

```
.
├── config/
│   ├── default_sim.yaml       # Default simulation parameters
│   └── field_schedule.json    # Example time-based field schedule
├── control/
│   └── control.json           # Live UI/manual control overrides
├── docs/
│   └── DESIGN.md              # Design notes and architecture
├── scripts/
│   ├── run_sim.py             # Main entry point
│   └── visualize.py           # Post-processing / visualization
├── sim/
│   ├── __init__.py
│   ├── config.py              # Config loading and validation
│   ├── field_controller.py    # Schedule + live-control field management
│   └── picmi_sim.py           # PICMI simulation definition
├── ui/
│   ├── app.py                 # Flask control UI
│   └── templates/index.html   # UI page
├── outputs/
│   ├── diagnostics/           # WarpX diagnostic output (generated)
│   ├── figures/               # Visualization images (generated)
│   └── logs/                  # Control/field logs (generated)
└── requirements.txt
```

## Requirements

### Core simulation
- Python 3.10+
- [WarpX](https://warpx.readthedocs.io/en/latest/install/users.html) with Python
  bindings (`pywarpx`) and PICMI support
- `numpy`

### UI and visualization (optional but recommended)
- `flask` (web control UI)
- `pyyaml` (config loading)
- `matplotlib` (visualization)
- `openpmd-api` and/or `yt` (reading WarpX/openPMD or plotfile diagnostics)

## Setup

### Runtime-adaptive setup (multi-machine)

The simulator may run on different machines (e.g. a laptop with CPU/older AMD GPU, or a desktop with NVIDIA RTX 3060). **`scripts/run_sim.py` performs a runtime environment preflight by default**:

- Checks local dependencies and detected hardware (e.g. NVIDIA CUDA GPUs).
- **Installs missing Python dependencies as needed** (pip) unless disabled.
- Can **adapt compute settings to the local machine** with `--auto-compute` (or via explicit `--gpu`/`--cpu` / run settings).
- Skips work for requirements that are already met.

Examples:
```bash
# Check/adapt and dry-run on this machine (no installs attempted)
python scripts/run_sim.py --dry-run --auto-compute --no-auto-install

# Normal run: preflight + install missing pip deps as needed + adapt compute
python scripts/run_sim.py --auto-compute
```

Flags: `--no-auto-setup`, `--no-auto-install`, `--auto-compute`, `--gpu`, `--cpu`, `--print-env`.

### 1. Manual/initial environment setup (optional)

You can also run the standalone setup script to check dependencies. It **skips anything already satisfied** and installs missing items when possible.

```bash
# Check environment
python scripts/setup_env.py

# Install missing dependencies where possible (pip packages; attempts conda/mamba for WarpX if available)
python scripts/setup_env.py --install
```

- Installs missing Python packages from `requirements.txt` via `pip` when `--install` is provided.
- Checks for `pywarpx` (WarpX). If missing and a conda/mamba/micromamba environment/tool is available, `--install` can attempt to install it; otherwise it prints manual instructions.
- Safe to re-run at any time.

### 2. Install WarpX manually (if needed)

If `pywarpx` is not available and automatic install is not possible:

```bash
conda create -n warpx -c conda-forge warpx pywarpx openpmd-api yt matplotlib flask pyyaml numpy
conda activate warpx
```

Or build WarpX from source with `-DWarpX_PYTHON=ON` following the
[official instructions](https://warpx.readthedocs.io/en/latest/install/cmake.html). For GPU (e.g. NVIDIA RTX 3060), use a CUDA-enabled WarpX build.

### 3. Install Python helpers only (alternative)

```bash
pip install -r requirements.txt
```

Note: `pywarpx`/`warpx` must still be installed separately via conda or a source build.

## Running the simulation

```bash
python scripts/run_sim.py --config config/default_sim.yaml \
  --schedule config/field_schedule.json \
  --control control/control.json \
  --run-settings control/run_settings.json
```

For a faster CPU/laptop example (modest grid/particle count, crossed E/B, short schedule):

```bash
# in the micromamba env on laptop: tst-warpx-cpu
python scripts/run_sim.py --config config/laptop_tuned.yaml --auto-compute --no-auto-install
python scripts/visualize.py --diag outputs/diagnostics --out outputs/figures
```

Useful options:
- `--steps N` override max steps
- `--run-settings PATH` launch-time compute settings (GPU/CPU, backend, device)
- `--gpu` / `--cpu` force GPU or CPU for this run
- `--dry-run` validate configuration and print the planned setup without
  importing/starting WarpX

Outputs are written under `outputs/`:
- `outputs/diagnostics/` — WarpX field/particle diagnostics
- `outputs/logs/field_control.csv` — applied field intensities over time

## Control UI

Start the UI in the same Python environment as the simulation tools (so it can launch runs/visualization), e.g. on the laptop:

```bash
MAMBA_ROOT_PREFIX=$HOME/micromamba $HOME/.local/bin/micromamba run -n tst-warpx-cpu \
  python ui/app.py --control control/control.json --run-settings control/run_settings.json --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`.

- **Compute / launch settings (start-time):** optionally enable GPU acceleration (e.g. NVIDIA RTX 3060, CUDA), set device/backend hints. The UI writes `control/run_settings.json`; `scripts/run_sim.py` reads this file at launch (`--run-settings`, default). GPU mode requires a WarpX/`pywarpx` build with the selected backend support and cannot be switched mid-run.
- **Live field control (runtime):** adjust electric/magnetic intensity scales and component multipliers. The UI writes `control/control.json`; the simulation can read it during a run and logs control state.
- **Run simulation (and visualize):** the UI can start `scripts/run_sim.py` in the background with a selected config (e.g. `config/laptop_tuned.yaml`) and, after completion, automatically run `scripts/visualize.py` to generate plots. Run status/log tail and generated figures from `outputs/figures/` are shown in the UI. Full run logs are saved under `outputs/logs/ui_run_*.log`.

You can still run the simulation and visualization manually from the terminal if preferred.

## Scheduled field changes

`config/field_schedule.json` defines time/step-based field intensity values.
Example:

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

`scripts/run_sim.py` merges schedule and live-control sources (live control
takes precedence when enabled).

## Visualization

After a run produces diagnostics:

```bash
python scripts/visualize.py --diag outputs/diagnostics/diag1 --out outputs/figures
```

Generates multiple aggregate field-intensity views, for example:
- **Line profiles** of |E| and |B| along domain axes/centerlines
- **2D slice heatmaps** of field magnitude
- **Quiver plots** of field vectors on a slice (E and B)

The exact plots depend on available diagnostic data and installed readers
(`openpmd-api`/`yt`/plotfile access).

## Design

See [docs/DESIGN.md](docs/DESIGN.md) for simulation choices (domain, species,
solver, field-control mechanism, diagnostics, and visualization strategy).

## Status / limitations

- This is a **familiarization scaffold**: the PICMI setup and control flow are
  implemented, but runtime behavior should be validated against the installed
  WarpX version (PICMI API details can vary across releases).
- Particle-particle interaction is represented in the standard PIC sense via
  self-consistent fields; explicit binary-collision modules can be added if
  required by the physical scenario.
- The UI is intentionally minimal (file-based control) to avoid coupling the
  simulation process to a web server.
