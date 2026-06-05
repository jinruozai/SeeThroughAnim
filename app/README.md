# Local Application Layer

This directory contains local deployment code that is separate from the upstream
`see-through` checkout.

- `bin/`: Windows entrypoints for local inference.
- `tools/`: local helpers for downloads, inference wrapping, and PSD cleanup.
- `server/`: FastAPI service with `/v1` assets, jobs, quick PSD/analyze/masks,
  part cutouts, standalone mask tools, OpenCV inpaint, workflows, presets,
  exports, diagnostics, and legacy post-processing endpoints.
- `core/`: reusable local logic for jobs, paths, background preprocessing, head crops,
  PSD diagnostics, and fidelity correction.

The upstream repository lives in `../upstream/see-through`. Runtime data stays at
the project root in `../models`, `../workspace`, and `../logs`.

## Entrypoints

```powershell
# Run quantized inference. PSD outputs are stripped of redundant masks and
# high-confidence visible pixels are written back into their owning layers.
# Green-screen inputs are auto-detected and converted to transparent PNG first.
# Paired parts such as hands, feet, eyes, eyebrows, eyelashes, and ears are
# split into -r/-l layers when two confident side groups are found.
app\bin\run_inference_quantized.bat --srcp workspace\inputs\image.png --save_to_psd

# Disable or force green-screen preprocessing when needed.
app\bin\run_inference_quantized.bat --srcp workspace\inputs\image.png --save_to_psd --preprocess_background none
app\bin\run_inference_quantized.bat --srcp workspace\inputs\image.png --save_to_psd --preprocess_background green

# Disable left/right instance splitting for debugging.
app\bin\run_inference_quantized.bat --srcp workspace\inputs\image.png --save_to_psd --no_instance_split_lr

# Backfill an existing PSD without running inference.
.venv\Scripts\python.exe app\tools\fpld_cli.py backfill-visible --psd workspace\outputs\image.psd

# Optional static correction layer for presentation-only fidelity.
.venv\Scripts\python.exe app\tools\fpld_cli.py enhance-psd --psd workspace\outputs\image.psd

# Start the local API server.
app\bin\run_server.bat

# Start the API server for LAN access.
app\bin\run_server.bat --host 0.0.0.0 --port 7860
```
