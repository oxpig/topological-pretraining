# ruff: noqa: E402  (warning filters must be set before torch_geometric and torch are imported)
import warnings

warnings.filterwarnings('ignore', module='^torch_geometric.*')
warnings.filterwarnings('ignore', category=UserWarning)

warnings.filterwarnings(
	'ignore', message=r".*accelerated via the 'torch-scatter' package.*"
)
warnings.filterwarnings(
	'ignore', message=r".*An issue occurred while importing 'pyg-lib'.*"
)
warnings.filterwarnings(
	'ignore', message=r".*An issue occurred while importing 'torch-scatter'.*"
)
warnings.filterwarnings(
	'ignore', message=r".*An issue occurred while importing 'torch-sparse'.*"
)

import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from joblib import Parallel, delayed
from results_io import save_nested_npz
from scipy.stats import pearsonr
from sklearn.metrics import (
	mean_absolute_error,
	mean_absolute_percentage_error,
	mean_squared_error,
	r2_score,
)

import topological_pretraining as tp

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

current_dir = Path.cwd()
script_dir = Path(__file__).parent
if current_dir != script_dir:
	print('Working directory is not the same as script directory. Exiting.')
	sys.exit(1)
DATA_DIR = Path('../../data')
DATA_DIR.exists()

ABLATION_DIR = Path('../../results/ablations')
ABLATION_DIR.mkdir(exist_ok=True, parents=True)

EXPERIMENT_DIR = ABLATION_DIR / '02_scratch_size'
EXPERIMENT_DIR.mkdir(exist_ok=True, parents=True)

os.environ['TORCH_USE_CUDA_DSA'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

standardizer = tp.data.mol.Standardizer(
	n_jobs=-1,
	verbose=True,
)

# downstream evaluation of pre-trained GIN model on Biogen datasets
biogen_data = {
	'Human_PPB': tp.data.load_dataset(
		'Human_PPB',
		root=DATA_DIR,
		verbose=True,
		standardizer=standardizer,
	),
	'Rat_PPB': tp.data.load_dataset(
		'Rat_PPB',
		root=DATA_DIR,
		verbose=True,
		standardizer=standardizer,
	),
	'Human_CLint': tp.data.load_dataset(
		'Human_CLint',
		root=DATA_DIR,
		verbose=True,
		standardizer=standardizer,
	),
	'Rat_CLint': tp.data.load_dataset(
		'Rat_CLint',
		root=DATA_DIR,
		verbose=True,
		standardizer=standardizer,
	),
	'Solu': tp.data.load_dataset(
		'Solu',
		root=DATA_DIR,
		verbose=True,
		standardizer=standardizer,
	),
	'Efflux': tp.data.load_dataset(
		'Efflux',
		root=DATA_DIR,
		verbose=True,
		standardizer=standardizer,
	),
}
all_molecules = {k: v.rdkit_mols.tolist() for k, v in biogen_data.items()}
model_params = {'act': 'hardswish', 'epochs': 50}

base_pt_params = yaml.safe_load(
	Path('../../config/pretrain/pt_gin/base.yaml').read_text()
)
pt_params = yaml.safe_load(
	Path(
		'../../config/pretrain/pt_gin/vocab_size/pt_gin_radius_2_vocab_2048.yaml'
	).read_text()
)
pt_params.update(base_pt_params['GIN']['model_kwargs'])

hyperparameters = dict(
	input_dim=pt_params['featurizer_kwargs']['radius'] + 1,
	node_embedding_dim=pt_params['node_embedding'],
	hidden_dim=pt_params['hidden_dim'],
	gnn_layers=pt_params['num_layers'],
	head_hidden_dim=pt_params['hidden_dim'],
	vocab_size=pt_params['featurizer_kwargs']['max_vocab_size'] + 1,  # +1 for UNK token
	head_layers=2,  # same as the number of layers in the MLP head of the PT model
	act=pt_params['act'],
	share_weights=pt_params['share_weights'],
	dropout=pt_params['dropout'],
	mlp_layers=pt_params['gnn_kwargs']['num_layers'],
	train_eps=pt_params['gnn_kwargs']['train_eps'],
	layer_pool_type=pt_params['layer_pool_type'],
	graph_pool_type=pt_params['graph_pool_type'],
	task='regression',
)
featurizer = base_pt_params['featurizer']
featurizer_kwargs = pt_params['featurizer_kwargs']

backup_dir = EXPERIMENT_DIR / 'backup'
backup_dir.mkdir(exist_ok=True, parents=True)


def run_performance(dataset_name):
	data = biogen_data[dataset_name]
	save_path = backup_dir / f'backup_{dataset_name}.npz'
	if save_path.exists():
		print(
			f'Skipping evaluation of {dataset_name} as it has already been processed.'
		)
		return
	else:
		print(f'Evaluating performance of {dataset_name}.')

	molecules = all_molecules[dataset_name]
	y = data.y.to_numpy()

	_performance_results = {}
	_performance_results[dataset_name] = {
		'MAE': np.zeros(100),
		'MSE': np.zeros(100),
		'MAPE': np.zeros(100),
		'R2': np.zeros(100),
		'Rho': np.zeros(100),
		'model_size': np.zeros(100),
	}

	def running_split(idx, split_num):
		# for idx, split in enumerate(range(5,105)):
		mol_dataset = tp.data.datasets.MolDataset(
			mols=molecules,
			y=y,
			featurizer=featurizer,
			featurizer_kwargs=featurizer_kwargs,
			extra_transform_kwargs={},
			verbose=True,
			fit_transform=False,
		)
		train_idx = np.where(data[f'split_{split_num}'] == 'Train')[0]
		test_idx = np.where(data[f'split_{split_num}'] == 'Test')[0]
		mol_dataset.reset(train_idx, test_idx)  # construct graphs
		train_X, train_y = mol_dataset.train
		test_X, test_y = mol_dataset.test
		model = tp.models.SklearnGIN(**hyperparameters)
		model.fit(train_X, train_y)
		preds = model.predict(test_X)
		out = {
			'MAE': mean_absolute_error(test_y, preds),
			'MSE': mean_squared_error(test_y, preds),
			'R2': r2_score(test_y, preds),
			'Rho': pearsonr(test_y, preds)[0],
			'model_size': sum(p.numel() for p in model.parameters()),
			'MAPE': mean_absolute_percentage_error(
				test_y[test_y != 0], preds[test_y != 0]
			),
		}
		print(f'Trial {idx} for {dataset_name} completed with MAE: {out["MAE"]:.4f}')
		return out

	scores = Parallel(n_jobs=10)(
		delayed(running_split)(idx, split_num)
		for idx, split_num in enumerate(range(5, 105))
	)
	for idx, score in enumerate(scores):
		for metric in score:
			_performance_results[dataset_name][metric][idx] = score[metric]
	save_nested_npz(save_path, _performance_results)


for dataset_name in biogen_data:
	run_performance(dataset_name)
