"""
Pickle-free saving and loading of the ablation results in results/ablations/<notebook>/.

- Nested results {dataset: {metric: array}} are stored as .npz with flattened "dataset,metric" keys,
  the same convention as results/benchmark_results.npz.
- Optuna studies are stored as hyperopt/<dataset>_trials.csv plus one hyperopt/best_params.yaml
  holding the best trial of every dataset.
"""

from pathlib import Path

import numpy as np
import yaml
from plotting_funcs import flatten_dict, renest_dict

SEP = ','


# save {dataset: {metric: array}} as .npz (written to a temporary file first so an interrupted save keeps the old file)
def save_nested_npz(path, nested):
	path = Path(path)
	tmp = path.with_suffix('.tmp.npz')
	np.savez_compressed(tmp, **flatten_dict(nested, sep=SEP))
	tmp.replace(path)


# load a file written by save_nested_npz back into {dataset: {metric: array}}
def load_nested_npz(path):
	with np.load(path, allow_pickle=False) as data:
		return renest_dict({key: data[key] for key in data.files}, sep=SEP)


# best trial of an optuna study as plain YAML-serialisable values
def study_summary(study):
	return {
		'direction': study.direction.name.lower(),
		'best_value': float(study.best_value),
		'best_trial': int(study.best_trial.number),
		'n_trials': len(study.trials),
		'best_params': {
			k: v.item() if isinstance(v, np.generic) else v
			for k, v in study.best_params.items()
		},
	}


# {dataset: study summary} from hyperopt/best_params.yaml ({} if nothing has been saved yet)
def load_best_params(hyperopt_dir):
	path = Path(hyperopt_dir) / 'best_params.yaml'
	if not path.exists():
		return {}
	return yaml.safe_load(path.read_text()) or {}


# save a dataset's study: its trials table and its entry in best_params.yaml; returns the entry
def save_study(hyperopt_dir, name, study):
	hyperopt_dir = Path(hyperopt_dir)
	hyperopt_dir.mkdir(parents=True, exist_ok=True)
	study.trials_dataframe().to_csv(hyperopt_dir / f'{name}_trials.csv', index=False)
	best = load_best_params(hyperopt_dir)
	best[name] = study_summary(study)
	(hyperopt_dir / 'best_params.yaml').write_text(
		yaml.safe_dump(best, sort_keys=False)
	)
	return best[name]
