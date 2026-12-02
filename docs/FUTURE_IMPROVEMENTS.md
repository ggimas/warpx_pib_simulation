# Future improvements / notes

Recorded for future sessions (not scheduled now).

## UI and visualization

- **3D, interactive plots**: current visualizations use `matplotlib` (static 2D slices/line profiles/quiver). Future work will need 3D field/particle views, ideally **interactively rotatable** in the UI/browser.
- **Evaluate plotting/visualization libraries**: examine `matplotlib` 3D capabilities/limits for this use case and compare alternatives (e.g. Plotly, PyVista/VTK, vispy, K3D, ipyvolume, or browser-based WebGL viewers) for:
  - interactive 3D rotation/zoom/pan
  - performance with simulation/diagnostic data sizes
  - ease of embedding in the existing Flask UI (or a different frontend)
  - export of static figures vs interactive views
  - compatibility with WarpX/openPMD/`yt` data workflows
- **UI integration**: decide whether to embed interactive plots directly in the UI, link to generated HTML/viewer artifacts, or provide a dedicated visualization workflow.
