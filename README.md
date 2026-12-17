# Neural-operator surrogates for transient groundwater flow

Code accompanying **Neural-Operator Surrogates for Transient Groundwater
Systems: Insights into Model Performance Trade-offs**, by Michael Edidem,
Ruopu Li, and Pouria Kharazi, accepted in *Advances in Water Resources*.

The study uses 1,200 MODFLOW-2005 scenarios for a heterogeneous unconfined
aquifer to compare how temporal conditioning and conservation training affect
hydraulic heads, local and domain water balance, and stream-aquifer exchange.

## Reproduce results from saved metrics

Download `02_results_and_figures.zip` from the paper's companion Figshare
deposit and extract it to a directory that contains `results/` and `analysis/`.
Run these commands from the repository root. Replace
`path/to/extracted_results` with the path to that directory.

```sh
python -m pip install -r requirements-analysis.txt
python reproduce_tables.py --root path/to/extracted_results --output reproduced_tables
```

The output directory must be new. The analysis dependency pin supports Python
3.9-3.12. The script needs NumPy and the saved results. It can run on a CPU
and reconstructs point estimates from the 141 evaluated runs. The companion
deposit also provides bootstrap intervals, final figures, simulation data,
and the 105 selected checkpoints.

## Simulation and training code

The `recovery/` package contains the simulator interface, model architectures,
temporal input handling, finite-volume residuals, and evaluation functions.
See `recorded_environment.json` for the software versions used in the study.
New runs using the causal-history adapter should use Python 3.10 or later.
Explore the entry points from the repository root:

```sh
python -m recovery.generate_dataset_b_v2 --help
python -m recovery.train_supervised_production --help
python -m recovery.train_physics_informed_production --help
```

Simulation regeneration requires MODFLOW-2005. Training and checkpoint reuse
require PyTorch and the recorded model settings and data partitions supplied
with the deposit. Release verification covered saved-metric replay and
checkpoint loading.

## Citation and license

Cite the accompanying article and the Figshare record for the data and results
you use. This repository's code is available under the [MIT License](LICENSE).
The companion Figshare data and results are available under CC BY 4.0.
