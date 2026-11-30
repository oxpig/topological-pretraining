"""
Write the numerical source data behind the paper's figures to CSV.

Each figure's export cell builds a long-format dataframe from the same objects the
figure is drawn from and passes it to `save_source_data`, which writes
`figure_source_data/main/<file id>_<slug>.csv` or `figure_source_data/supplementary/<SI subsection>/<file id>_<slug>.csv`
and records it in `figure_source_data/manifest.csv`.
`write_readme` builds `figure_source_data/README.md` from the manifest.

Usage from a notebook in `notebooks/` or `notebooks/ablations/`:
    import sys; sys.path.insert(0, "..")  # from notebooks/ablations
    from source_data_utils import save_source_data, plain_label
"""

import fcntl
import re
from pathlib import Path

import pandas as pd

SOURCE_DATA_DIR = Path(__file__).resolve().parents[1] / 'figure_source_data'
MANIFEST_COLUMNS = [
	'file',
	'section',
	'figure',
	'latex_label',
	'panels',
	'notebook',
	'description',
]
SECTION_TITLES = {'main': 'Figure', 'supplementary': 'Supplementary Figure'}

# Supplementary Information subsection of each supplementary figure: (first figure, last figure, subdirectory)
SI_SUBSECTIONS = [
	(1, 5, 'SI1_1_metric_violin_plots'),
	(6, 25, 'SI1_2_multiple_comparisons'),
	(26, 36, 'SI1_3_box_plots'),
	(37, 42, 'SI1_4_effect_sizes_vs_cv_repeats'),
	(43, 48, 'SI1_6_downstream_model_architecture'),
	(49, 54, 'SI1_7_substructure_importance'),
	(55, 58, 'SI1_8_atom_features_ablation'),
	(59, 63, 'SI1_9_random_init_ablation'),
	(64, 67, 'SI1_10_message_passing_ablation'),
	(68, 68, 'SI1_11_scratch_gin_size_ablation'),
	(69, 71, 'SI1_12_metric_distributions'),
	(73, 77, 'SI4_3_train_test_similarities'),
	(78, 80, 'SI4_4_label_distributions'),
	(81, 101, 'SI5_2_hyperparameter_tuning'),
]


# output directory (relative to the source data directory) of a figure's csv files
def figure_dir(section, number):
	if section == 'main':
		return Path('main')
	for first, last, subdir in SI_SUBSECTIONS:
		if first <= int(number) <= last:
			return Path('supplementary') / subdir
	raise ValueError(f'Supplementary Figure {number} is not in SI_SUBSECTIONS.')


# convert matplotlib mathtext display names to plain text
def plain_label(label):
	if not isinstance(label, str):
		return label
	s = label.replace('$', '')
	s = re.sub(r'\\(uparrow|downarrow)\s*', '', s)
	for _ in range(3):  # nested commands
		s = re.sub(r'\\(?:text|mathrm|mathit|mathbf)\{([^{}]*)\}', r'\1', s)
	s = re.sub(r'_\{([^{}]*)\}', r'_\1', s)
	s = re.sub(r'\^\{([^{}]*)\}', r'^\1', s)
	s = (
		s.replace(r'\%', '%')
		.replace(r'\gamma', 'gamma')
		.replace(r'\rho', 'rho')
		.replace(r'\ ', ' ')
	)
	s = s.replace('\\', '')
	return re.sub(r'\s+', ' ', s).strip()


# file id used as the file name prefix
def file_id(section, number):
	if section == 'main':
		return f'Fig{int(number)}'
	if section == 'supplementary':
		return f'SuppFig{int(number):03d}'
	raise ValueError(
		f"Unknown section {section!r}; expected 'main' or 'supplementary'."
	)


# write one source data csv and record it in the manifest
def save_source_data(
	df,
	section,
	number,
	slug,
	latex_label,
	notebook,
	description,
	panels='',
	source_data_dir=SOURCE_DATA_DIR,
	keep_columns=(),
):
	# keep_columns
	source_data_dir = Path(source_data_dir)
	out_dir = source_data_dir / figure_dir(section, number)
	out_dir.mkdir(parents=True, exist_ok=True)
	name = f'{file_id(section, number)}_{slug}.csv'

	df = df.copy()
	for col in df.columns:
		if df[col].dtype == object and col not in keep_columns:
			df[col] = df[col].map(plain_label)
	df.to_csv(out_dir / name, index=False)

	# upsert the manifest row for this file (locked, as notebooks may run in parallel)
	manifest_path = source_data_dir / 'manifest.csv'
	with open(source_data_dir / '.manifest.lock', 'w') as lock:
		fcntl.flock(lock, fcntl.LOCK_EX)
		_upsert_manifest(
			manifest_path,
			{
				'file': (figure_dir(section, number) / name).as_posix(),
				'section': section,
				'figure': f'{SECTION_TITLES[section]} {int(number)}',
				'latex_label': latex_label,
				'panels': panels,
				'notebook': notebook,
				'description': description,
			},
		)
	return out_dir / name


def _upsert_manifest(manifest_path, row):
	if manifest_path.exists():
		manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
	else:
		manifest = pd.DataFrame(columns=MANIFEST_COLUMNS)
	manifest = manifest[manifest['file'] != row['file']]
	manifest = pd.concat([manifest, pd.DataFrame([row])], ignore_index=True)
	manifest['_order'] = manifest['section'].map({'main': 0, 'supplementary': 1})
	manifest['_number'] = (
		manifest['figure'].str.extract(r'(\d+)$', expand=False).astype(int)
	)
	manifest = manifest.sort_values(['_order', '_number', 'file']).drop(
		columns=['_order', '_number']
	)
	manifest.to_csv(manifest_path, index=False)


README_HEADER = """# Source data

Numerical source data for the figures in the main text (`main/`) and the Supplementary Information (`supplementary/`).
Supplementary files are grouped by the Supplementary Information subsection containing the figure
(e.g. `supplementary/SI1_3_box_plots/`).
Each CSV holds the values plotted in one figure (or one figure's panels, given by a `panel` column);
files ending `_significance` hold the significance annotations drawn on a figure.
`manifest.csv` maps every file to its figure, the notebook that produced it and a short description.
Figures that are schematics (main text Figures 9 and 10, Supplementary Figure 72) have no source data.

## Conventions

- Files are long format: one row per plotted value.
- Dataset and method names are the labels used in the figures, written as plain text
  (e.g. `ECFP_S&S` is ECFP folded with Sort & Slice; `ECFP_hashed` and `FCFP_hashed` are hashed fingerprints).
- Metrics: `R2` (coefficient of determination), `Pearson` (Pearson correlation), `MAPE` (mean absolute percentage error, %),
  `MAE` (mean absolute error, in the units of the dataset label), `AUROC`, `AUCPR`, `MCC` (Matthews correlation coefficient),
  `EF10`, `EF5`, `EF1`, `EF05` (enrichment factors at 10%, 5%, 1% and 0.5%).
  Higher is better for all metrics except MAPE and MAE.
- `repeat` indexes a repeat of 5-fold cross-validation; the plotted value for a repeat is the mean over its test folds
  (folds excluded from metric calculation are left out of the mean).
- Statistical tests are two-sided Wilcoxon signed-rank tests on the paired repeat values.
  `p_value` is Bonferroni-corrected over all pairwise comparisons within a dataset and metric unless a file says otherwise.
- Effect sizes are rank-biserial correlations, `effect_size = r_rb(method_a, method_b)`;
  positive values mean `method_a` has the larger metric values.
  Exceptions: the train-test similarity tests (Supplementary Figures 73-77) are sign-flip permutation tests on the
  Wasserstein-1 distance with Holm correction (`p_value_holm`), and Supplementary Figures 37-42 give the median and
  interquartile range of each statistic over random subsets of CV repeats.
- Significance stars: `ns` p >= 0.05, `*` p < 0.05, `**` p < 0.01, `***` p < 0.001, `****` p < 0.0001.
- Missing values: folds where a metric is undefined (e.g. Pearson correlation of constant predictions) are left out of
  the repeat mean, in the same way as folds excluded from metric calculation. A `p_value` is empty where the test is
  undefined because both methods have identical values in every repeat (e.g. an MCC of 0); the figures show these
  comparisons as `ns`. Structure columns are empty for the unknown-substructure (UNK) token.

## Files
"""


def write_readme(source_data_dir=SOURCE_DATA_DIR):
	source_data_dir = Path(source_data_dir)
	manifest = pd.read_csv(
		source_data_dir / 'manifest.csv', dtype=str, keep_default_na=False
	)
	lines = [README_HEADER]
	for section, title in (
		('main', 'Main text'),
		('supplementary', 'Supplementary Information'),
	):
		rows = manifest[manifest['section'] == section]
		if rows.empty:
			continue
		lines.append(f'\n### {title}')
		folders = rows['file'].map(lambda f: Path(f).parent.as_posix())
		for folder in folders.unique():
			lines.append(
				f'\n#### `{folder}/`\n\n| File | Figure | Description |\n|---|---|---|'
			)
			for _, r in rows[folders == folder].iterrows():
				figure = r['figure'] + (f' ({r["panels"]})' if r['panels'] else '')
				lines.append(
					f'| `{Path(r["file"]).name}` | {figure} | {r["description"]} |'
				)
	(source_data_dir / 'README.md').write_text('\n'.join(lines) + '\n')


# \label{fig:...} of each figure environment of a LaTeX file, in order (figure n is entry n - 1)
def _figure_labels(tex_path):
	text = re.sub(r'(?<!\\)%.*', '', Path(tex_path).read_text())  # drop comments
	envs = re.finditer(r'\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}', text, re.S)
	return [re.findall(r'\\label\{(fig:[^}]*)\}', env.group(1)) for env in envs]


# compare manifest figure numbers with the order of figures in the manuscript source; returns a list of problems
def check_numbering(main_tex, supplementary_tex, source_data_dir=SOURCE_DATA_DIR):
	manifest = pd.read_csv(
		Path(source_data_dir) / 'manifest.csv', dtype=str, keep_default_na=False
	)
	problems = []
	for section, tex in (('main', main_tex), ('supplementary', supplementary_tex)):
		numbers = {
			label: n
			for n, labels in enumerate(_figure_labels(tex), 1)
			for label in labels
		}
		rows = manifest[manifest['section'] == section]
		for _, r in rows.drop_duplicates(['latex_label', 'figure']).iterrows():
			old, new = int(r['figure'].split()[-1]), numbers.get(r['latex_label'])
			if new != old:
				problems.append(
					f'{section} {r["latex_label"]}: manifest {old}, manuscript {new}'
				)
		for label, n in sorted(numbers.items(), key=lambda x: x[1]):
			if label not in set(rows['latex_label']):
				problems.append(f'{section} {n} {label}: no source data')
	return problems


if __name__ == '__main__':
	write_readme()
	print(f'Wrote {SOURCE_DATA_DIR / "README.md"}')
