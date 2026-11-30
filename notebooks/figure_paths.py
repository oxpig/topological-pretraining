"""
Where the notebooks save their figures.

Every notebook in `notebooks/` and `notebooks/ablations/` saves figures through `figure_path`, which gives
one layout under a single root:

    $FIGURES_DIR                      (default: <repo>/figures)
        main_body/                    figures in the main text (MAIN_BODY_FIGURES)
        supplementary/<topic>/        everything else, grouped by topic

The root can be changed with the FIGURES_DIR environment variable (or an `.env` file, which the notebooks
load), and the file type with FILE_FORMAT (default: pdf). File names match the names used in the manuscript.

Usage from a notebook in `notebooks/` or `notebooks/ablations/`:
    import sys; sys.path.insert(0, "..")  # from notebooks/ablations
    from figure_paths import figure_path, figures_dir
    fig.savefig(figure_path("chembl_violins", "benchmark/chembl"), bbox_inches="tight")
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# figures included in the main text (main.tex, figure1-8.pdf); every other figure is supplementary
MAIN_BODY_FIGURES = {
	'biogen_violins',  # Figure 1
	'biogen_heatmap_R2',  # Figure 2
	'random_init_gin_r2',  # Figure 3
	'molnet_violins',  # Figure 4
	'lightgbm_vs_kernel_ridge_regression_r2',  # Figure 5
	'tanimoto_violins',  # Figure 6
	'tanimoto_heatmap_R2',  # Figure 7
	'qmugs_coverage',  # Figure 8
}


# root directory for all figures (read at call time, so it follows a FIGURES_DIR loaded from .env)
def figures_dir():
	return Path(os.environ.get('FIGURES_DIR', REPO_ROOT / 'figures'))


# full path for a figure: main_body/<name> for main-text figures, otherwise supplementary/<topic>/<name>
def figure_path(name, topic, file_format=None):
	file_format = file_format or os.environ.get('FILE_FORMAT', 'pdf')
	sub_dir = (
		Path('main_body')
		if name in MAIN_BODY_FIGURES
		else Path('supplementary') / topic
	)
	path = figures_dir() / sub_dir / f'{name}.{file_format}'
	path.parent.mkdir(parents=True, exist_ok=True)
	return path
