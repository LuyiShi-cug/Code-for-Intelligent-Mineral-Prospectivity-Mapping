# Mineral systems graph Transformer

This repository contains the code for the manuscript "Integrating Mineral Systems Knowledge and Multi-Relational Graph Learning for Mineral Prospectivity Mapping."

Run prospectivity mapping on your own prepared grid, from graph construction to figures. No study data are included.

**Environment:** Python 3.9, PyTorch 2.2, NumPy 1.x, pandas, SciPy, scikit-learn, joblib and Matplotlib. Proxy training also requires `torch-geometric`.

**Input:** one CSV row per grid cell, with a unique ID and projected cell-center coordinates in metres. `unit` and `fault` are geological affiliations; blank or `0` means unassigned. Deposit labels are `1`, sampled background labels are `0`, and unlabeled nodes are blank, `-1` or `2`. Every labeled node needs a spatial group; both splits must contain both classes in training and testing.

Create a JSON file using your column names and holdout group in place of `~`. List all CLR geochemical columns in order (39 in the study). The default distances give eight neighbors on a 1 km grid.

```json
{
  "columns": {"node_id":"~", "x":"~", "y":"~", "unit":"~", "fault":"~", "label":"~", "group":"~"},
  "geochemistry": ["~", "~"],
  "proxy_columns": {"source":"~", "transport":"~"},
  "holdout": "~", "grid_step": 1000, "neighbor_distance": 1500
}
```

Supply two proxy probabilities, or replace `proxy_columns` with the following to train them. Each target is a prepared geological proximity label or weight (`1` for positive), separate from the deposit label. Optional `--proxy-diagnostics` adds permutation importance and a geochemical autoencoder diagnostic.

```json
"proxy_training": {"source":{"features":["~"],"target":"~"}, "transport":{"features":["~"],"target":"~"}}
```

**Run:** replace the placeholders with the CSV, JSON and a new output directory outside the source folder. CPU is the default; use `--device cuda` for GPU.

```sh
python run_pipeline.py --nodes "~" --config "~" --output "~"
```

The run compares four models under random and spatial splits and leave-one-deposit-out (LODO) validation, and five ablations under the random split. All stochastic stages use the fixed release seed `20260708` from `settings.py`. Predictions, checkpoints, graph edges (zero-based row indices), metrics and English PNG/PDF figures are written to the output directory. Fixed-split rank scores use midpoint percentiles; LODO uses `1 - average descending rank / node count`. Masking reports the original probability minus the probability after replacing one branch by its mean. Redraw figures with `python visualize.py --output "~"`.
