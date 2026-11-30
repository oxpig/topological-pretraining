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

### Figures

The notebooks in `notebooks/` and `notebooks/ablations/` save their figures through [`notebooks/figure_paths.py`](./notebooks/figure_paths.py), using one layout:

```
$FIGURES_DIR                 (default: figures/ in the repository root)
    main_body/               figures in the main text
    supplementary/<topic>/   supplementary figures, e.g. benchmark/chembl/, tuning/, statistical_tests/
```

Set `FIGURES_DIR` (and optionally `FILE_FORMAT`, default `pdf`) as environment variables or in an `.env` file to save elsewhere. The numerical source data behind each figure is written to [`figure_source_data/`](./figure_source_data/).
