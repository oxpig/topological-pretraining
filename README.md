# topological-pretraining

This repository contains the code for "On Improving Graph Neural Networks for QSAR via pre-training on Extended-Connectivity Fingerprints". Preprint can be found [here](https://arxiv.org/abs/2605.10722).

## Installing within conda env

```shell
git clone git@github.com:oxpig/topological-pretraining.git
cd topological-pretraining
conda env create --file environment.yaml
conda activate topological-pretraining
```

For using CUDA, change `cpu` in `https://data.pyg.org/whl/torch-2.8.0+cpu.html` to `cu{CUDA VERSION}` (e.g., `cu124`) in the [environment.yaml](./environment.yaml).

## Notebooks

See:
- [Quickstart notebook](./notebooks/00_quickstart.ipynb) for basic usage.
- [Dataset notebook](./notebooks/01_datasets.ipynb) for loading and setting up datasets.
- [Models notebook](./notebooks/02_models.ipynb) for basic model demonstrations.
- [Benchmark evaluations](./notebooks/03_benchmark_evaluation.ipynb) for statistical tests and visualisations.
- [Substructure importance notebook](./notebooks/04_substructure_importance.ipynb) for estimating pre-trained GIN substructure importance.

### Data

The source data for this work, including the source data for figures and ablation results is deposited on Zenodo: [10.5281/zenodo.24693872](https://doi.org/10.5281/zenodo.24693872)

The deposit contains:

| File | Contents |
|---|---|
| `figure_source_data.zip` | One CSV per figure or panel (main text Figures 1–8, Supplementary Figures 1–101), with `manifest.csv` mapping each file to its figure and notebook |
| `results.zip` | `results/importance/` and `results/ablations/`, plus a copy of `results/benchmark_results.npz` |

To reproduce the figures, download both archives and unzip them in the repository root:

```shell
unzip results.zip
unzip figure_source_data.zip
```

The notebooks then find the files at their default paths. To keep the results elsewhere, set `RESULTS_DIR` as an environment variable or in an `.env` file.

`results/benchmark_results.npz` is also included in this repository, so the benchmark notebooks (`03`, `04` and `notebooks/ablations/03`–`07`) run without downloading anything. The ablation notebooks read their results from `results/ablations/<notebook name>/`:

| Notebook | Results |
|---|---|
| `00_atom_features` | `results/ablations/00_atom_features/` |
| `01_message_passing` | `results/ablations/01_message_passing/` |
| `02_scratch_size` | `results/ablations/02_scratch_size/` |
| `08_random_init_gin` | `results/ablations/08_random_init_gin/` |
| `09_lightgbm_vs_kernel_ridge` | `results/ablations/09_lightgbm_vs_kernel_ridge/` |

No result file needs pickle to load: arrays are `.npz` (`numpy.load(..., allow_pickle=False)`), and hyperparameter searches are CSV and YAML.

Not included: per-split model predictions (~52 GB) and pre-training checkpoints. Both can be regenerated with `main.py` and the ablation scripts; the predictions are also available on request.

The pre-trained models used in the paper are in [`pt_models/`](./pt_models/), and the benchmark datasets are in [`data/`](./data/).

### Figures

The notebooks in `notebooks/` and `notebooks/ablations/` save their figures through [`notebooks/figure_paths.py`](./notebooks/figure_paths.py), using one layout:

```
$FIGURES_DIR                 (default: figures/ in the repository root)
    main_body/               figures in the main text
    supplementary/<topic>/   supplementary figures, e.g. benchmark/chembl/, tuning/, statistical_tests/
```

Set `FIGURES_DIR` (and optionally `FILE_FORMAT`, default `pdf`) as environment variables or in an `.env` file to save elsewhere. The numerical source data behind each figure is written to [`figure_source_data/`](./figure_source_data/).
