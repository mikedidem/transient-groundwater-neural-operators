# Neural-Operator Surrogates for Transient Groundwater Systems

Research software for **Neural-Operator Surrogates for Transient Groundwater Systems:
Insights into Model Performance Trade-offs**, by Michael Edidem, Ruopu Li,
and Pouria Kharazi, published in *Advances in Water Resources*.

If you use this code in your research, please cite the accompanying article. [Journal article](https://doi.org/10.1016/j.advwatres.2026.105621)

[Download the data, results, and trained models on Figshare](https://doi.org/10.6084/m9.figshare.35367898)

The study uses 1,200 MODFLOW-2005 simulations of a heterogeneous unconfined
aquifer to evaluate how temporal conditioning and conservation training affect
hydraulic-head accuracy, local and domain water balance, and stream–aquifer exchange.

## Choose the files you need

| Task | File |
| --- | --- |
| Load the simulations, conductivity field, and fixed data partitions | `01_simulation_data.zip` |
| Inspect the figures or reproduce tables from saved metrics | `02_results_and_figures.zip` |
| Reuse one of the 105 selected PyTorch checkpoints | `03_selected_models.zip` |
| Download the archived code snapshot | `04_reproduction_code.zip` |

The archives, data dictionary, and file checksums are available in the
[Figshare deposit](https://doi.org/10.6084/m9.figshare.35367898).

## Reproduce tables from saved metrics

Extract `02_results_and_figures.zip` and identify the directory that contains
`results/` and `analysis/`. From the GitHub repository root, run the commands
below with that directory as `--root`. Choose a new directory for `--output`.

```sh
python -m pip install -r requirements-analysis.txt
python reproduce_tables.py --root path/to/extracted_results --output reproduced_tables
```

The pinned analysis dependency supports Python 3.9–3.12. This CPU workflow uses
NumPy to validate 141 saved run records and reconstruct table point estimates.
The archived aggregate results include the reported bootstrap intervals.

## Simulation and training code

The `recovery/` package contains the MODFLOW interface, DeepONet, MIONet and
FNO architectures, temporal input handling, finite-volume residuals, and
evaluation functions. See the [recorded environment](recorded_environment.json)
for the software versions used in the study. Use Python 3.10 or later for new
runs with the causal-history adapter.

Run these commands from the repository root to inspect each entry point.

```sh
python -m recovery.generate_dataset_b_v2 --help
python -m recovery.train_supervised_production --help
python -m recovery.train_physics_informed_production --help
```

Simulation regeneration requires a MODFLOW-2005 executable. Training and
checkpoint reuse require PyTorch. For a selected checkpoint, use
`results/RUN_INDEX.csv` to locate its model configuration and training summary.
Use the fixed partitions in the simulation archive to reproduce the data split.
Release verification covered saved-metric replay and checkpoint loading.

## Citation and license

Cite the [journal article](https://doi.org/10.1016/j.advwatres.2026.105621) and the [Figshare record](https://doi.org/10.6084/m9.figshare.35367898)
when reusing data, results, or checkpoints. For a code citation, use
[`CITATION.cff`](CITATION.cff).

The code is released under the [MIT License](LICENSE). The Figshare data and
results are licensed under CC BY 4.0.
