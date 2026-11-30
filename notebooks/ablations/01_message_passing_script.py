import gc
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import torch
import yaml
from results_io import load_best_params, load_nested_npz, save_nested_npz, save_study
from scipy.stats import pearsonr
from sklearn.metrics import (
	mean_absolute_error,
	mean_absolute_percentage_error,
	mean_squared_error,
	r2_score,
)
from torcheval.metrics import MultilabelBinnedAUPRC
from tqdm import tqdm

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

EXPERIMENT_DIR = ABLATION_DIR / '01_message_passing'
EXPERIMENT_DIR.mkdir(exist_ok=True, parents=True)

# downloading QMugs dataset
standardizer = tp.data.mol.Standardizer(
	n_jobs=-1,
	verbose=True,
)
qmugs = tp.data.load_dataset(
	'QMugs',
	root=DATA_DIR,
	verbose=True,
	standardizer=standardizer,
)


# loading molecules from QMugs dataset
# using ECFP4 2048 Tanimoto filtered subset at a threshold of 0.5
tanimoto_subset = qmugs[qmugs['tanimoto_filter_0.5'].eq(True)].index
tanimoto_subset = qmugs.rdkit_mols[tanimoto_subset].tolist()

# delete QMugs dataset from memory to free up space
del qmugs

# settings for pretraining target
targets = {
	'ECFP': {
		'transform_kwargs': {
			'fpsize': 2048,
			'radius': 2,
			'chirality': True,
		},
	}
}

featurizer_kwargs = {
	'transform_kwargs': {
		'max_vocab_size': 2048,
		'radius': 2,
		'chirality': True,
	},
	'n_jobs': -1,
	'verbose': True,
}
featurizer = tp.featurization.MorganGraphFeaturizer(**featurizer_kwargs)

# create graphs
qmugs_graphs = EXPERIMENT_DIR / 'qmugs_graphs'
qmugs_graphs.mkdir(exist_ok=True, parents=True)
dataset = tp.data.datasets.GraphDataset(
	root=qmugs_graphs,
	featurizer=featurizer,
	molecules=tanimoto_subset,
	fit_featurizer=True,
	verbose=True,
	targets=targets,
)
del tanimoto_subset  # delete tanimoto_subset from memory to free up space

# load config
config = yaml.safe_load(Path('../../config/pretrain/pt_gin/base.yaml').read_text())
batch_size = config['batch_size']
warmup_epochs = config['warmup_epochs']
lr_decay_half_life = config['lr_decay_half_life']
epochs = config['epochs']
class_weights = config['class_weights']
gin_kwargs = config['GIN']['model_kwargs']
### Pre-training the GIN with conventional atomic graph features
dataloader = tp.data.loader.DataLoader(dataset, batch_size=batch_size, shuffle=True)


gin_kwargs['input_dim'] = dataset[0].x.size(1)
gin_kwargs['node_embedding'] = (
	len(dataset.featurizer.node_types),
	gin_kwargs['node_embedding'],
)
num_layers = gin_kwargs.pop('num_layers')

# model setup
gin = tp.nn.GIN(num_layers=0, **gin_kwargs)

gin.to(device)

example_graph = dataset[0].to(device)
example_output = gin(**example_graph)
pooled_output_shape = example_output['global_state'].shape[-1]
encoder = tp.nn.mlp.MLP(
	input_dim=pooled_output_shape,
	output_dim=gin_kwargs['hidden_dim'],
	hidden_dim=gin_kwargs['hidden_dim'],
	num_layers=num_layers,
	dropout=gin_kwargs['dropout'],
	batch_norm=gin_kwargs['batch_norm'],
	act=gin_kwargs['act'],
	final_act=gin_kwargs['act'],
)
encoder.to(device)


head = tp.nn.BinaryHead(
	input_dim=gin_kwargs['hidden_dim'],
	hidden_dim=gin_kwargs['hidden_dim'],
	output_dim=2048,
	num_layers=2,
	act=gin_kwargs['act'],
	dropout=gin_kwargs['dropout'],
	batch_norm=gin_kwargs['batch_norm'],
	class_weights=dataset.targets['ECFP']['class_weights'],
)
head.to(device)

model = torch.nn.ModuleDict(
	{
		'gin': gin,
		'encoder': encoder,
		'pred_head': head,
	}
)
model = model.to(device)


num_params = sum(p.numel() for p in model.parameters())
lr = num_params**-0.5
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
num_gin_params = sum(p.numel() for p in gin.parameters())
print(f'Number of parameters: {num_params}, learning rate: {lr:.2e}')
print(f'Number of GIN parameters: {num_gin_params}')
print(model)

# pretraining setup
num_batches = len(dataloader)
warmup_steps = int(num_batches * warmup_epochs)
steps_in_5_epochs = int(num_batches * lr_decay_half_life)
gamma_for_halflife_5_epochs = 0.5 ** (1 / steps_in_5_epochs)
scheduler = torch.optim.lr_scheduler.SequentialLR(
	optimizer=optimizer,
	milestones=[warmup_steps],
	schedulers=[
		torch.optim.lr_scheduler.LinearLR(
			optimizer,
			start_factor=0.5,
			end_factor=1.0,
			total_iters=warmup_steps,
		),
		torch.optim.lr_scheduler.ExponentialLR(
			optimizer, gamma=gamma_for_halflife_5_epochs
		),
	],
)

checkpoint_dir = EXPERIMENT_DIR / 'checkpoints'
checkpoint_dir.mkdir(exist_ok=True, parents=True)
checkpoints = list(checkpoint_dir.glob('*model_epoch*.pt'))
if len(checkpoints) > 0:
	print(f'Found {len(checkpoints)} checkpoints. Loading the latest checkpoint.')
	latest_checkpoint = max(checkpoints, key=lambda x: x.stat().st_mtime)
	latest_epoch = int(latest_checkpoint.stem.split('_')[-1])
	scheduler.last_epoch = (latest_epoch + 1) * num_batches
else:
	latest_checkpoint = None
	latest_epoch = -1
params = (
	torch.load(latest_checkpoint, map_location=device) if latest_checkpoint else None
)
model.load_state_dict(params) if params else None

# Pretraining loop
model.train()
batch_loss_path = EXPERIMENT_DIR / 'pt_batch_loss.pt'
batch_loss = torch.load(batch_loss_path) if batch_loss_path.exists() else []

epoch_pbar = tqdm(range(epochs), unit='epoch', mininterval=60)
epoch_pbar.update(latest_epoch + 1)
batch_pbar = tqdm(
	total=num_batches,
	desc='Batch loss: {}',
	unit='batch',
	mininterval=120,
)
for epoch in range(latest_epoch + 1, epochs):
	batch_pbar.reset()
	epoch_loss = 0
	model.train()
	for batch in dataloader:
		batch = batch.to(device)
		y = batch.ECFP
		optimizer.zero_grad()
		batch_out = model['gin'](
			x=batch.x,
			edge_index=batch.edge_index,
			batch=batch.batch,
		)['global_state']
		batch_out = model['encoder'](batch_out)
		pred = model['pred_head'](batch_out)
		y = y.type(pred.dtype)
		loss = model['pred_head'].loss(pred=pred, y=y)
		loss.backward()
		optimizer.step()
		batch_loss.append(loss.item())
		scheduler.step()
		batch_pbar.set_description(f'Batch loss: {loss.item():.4f}')
		batch_pbar.update(1)
	torch.save(model.state_dict(), checkpoint_dir / f'pt_model_epoch_{epoch}.pt')
	torch.save(batch_loss, batch_loss_path)
	torch.cuda.empty_cache()
	gc.collect()
	epoch_pbar.update(1)
epoch_pbar.close()
batch_pbar.close()
torch.cuda.empty_cache()
gc.collect()


# pre-training loss and AUCPR evaluation
epoch_results_path = EXPERIMENT_DIR / 'pt_epoch_results.pt'
if epoch_results_path.exists():
	epoch_results = torch.load(epoch_results_path)

else:
	epoch_results = {'AUCPR': []}
	model.eval()
	epoch_pbar = tqdm(range(epochs), unit='epoch', mininterval=60)
	print('Evaluating pre-training AUCPR for each epoch...')
	for epoch in range(epochs):
		state_dict = torch.load(
			checkpoint_dir / f'pt_model_epoch_{epoch}.pt', map_location=device
		)
		model.load_state_dict(state_dict)
		# use binned version of AUCPR to avoid memory issues
		aucpr_metric = MultilabelBinnedAUPRC(
			num_labels=2048, average='macro', device='cpu'
		)
		for batch in dataloader:
			batch = batch.to(device)
			batch_out = model['gin'](
				x=batch.x,
				edge_index=batch.edge_index,
				batch=batch.batch,
			)['global_state']
			batch_out = model['encoder'](batch_out)
			pred = model['pred_head'](batch_out)
			pred = pred.detach().cpu()
			y = batch.ECFP.detach().cpu()
			aucpr_metric.update(pred, y)
		aucpr = aucpr_metric.compute()
		epoch_results['AUCPR'].append(aucpr)

		epoch_pbar.update(1)
		del y, pred, batch_out, batch
		torch.cuda.empty_cache()
		gc.collect()
	epoch_pbar.close()
	torch.save(epoch_results, epoch_results_path)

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

# Load the pre-trained GIN model
gin_kwargs['input_dim'] = dataset[0].x.shape[1]
gin_kwargs['num_layers'] = 0
model_dict = {
	'featurizer': featurizer.to_dict(),
	'main': {
		'state': model['gin'].state_dict(),
		'cls': model['gin'].__class__.__name__,
		'kwargs': gin_kwargs,
	},
}
pt_gin = tp.featurization.pretrained.PreTrainedGNN(
	params=model_dict,
	asarray=False,
)
pt_encoder = model['encoder']
pt_encoder.to(device)
pt_encoder.eval()


# hyperparameter optimization function
# same as hyperoptimization for pre-trained models with learnable ECFP embeddings
# see: ../../topological_pretraining/benchmark.py
def hyperopt(
	hyperparameters,
	X,
	y,
	splits,
):
	def hyperopt_objective(trial):
		params = {}
		for key, value in hyperparameters.items():
			target = value.get('target')
			if target is None:
				raise KeyError(f'No distribution provided for hyperparameter {key}.')
			value = {k: v for k, v in value.items() if k != 'target'}
			if target == 'int':
				p = trial.suggest_int(key, **value)
			elif target == 'float':
				p = trial.suggest_float(key, **value)
			elif target == 'categorical':
				p = trial.suggest_categorical(key, **value)
			else:
				raise ValueError(
					'Invalid target. Must be one of "int", "float", or "categorical".'
				)
			params[key] = p
		out = np.full(len(splits), fill_value=np.inf)
		for i, (train_idx, test_idx) in enumerate(splits):
			X_train, X_test = X[train_idx], X[test_idx]
			y_train, y_test = y[train_idx], y[test_idx]
			model = lgb.LGBMRegressor(n_jobs=-1, verbose=-1, **params)
			model.fit(X_train, y_train)
			preds = model.predict(X_test)
			out[i] = mean_absolute_error(y_test, preds)
		return out.mean()

	study = optuna.create_study(direction='minimize')
	study.optimize(hyperopt_objective, n_trials=50)
	return study


# load hyperparameter ranges and categories for LGBM model
hyperparameters = yaml.safe_load(Path('../../config/base/lgbm.yaml').read_text())[
	'LGBM'
]['model_hyperparameters']
hyperparameters.pop('tuning')
hyperparameters.pop('trials')
hyperparameters.pop('num_splits')
# best hyperparameters per dataset in hyperopt/best_params.yaml, trials in hyperopt/<dataset>_trials.csv
hyperopt_dir = EXPERIMENT_DIR / 'hyperopt'
hyperopt_results = load_best_params(hyperopt_dir)

# loop through Biogen datasets and perform hyperparameter optimization
for name, data in biogen_data.items():
	if name in hyperopt_results:
		print(f'Skipping {name} as it has already been processed.')
		continue
	data_mols = data.rdkit_mols.tolist()
	X = pt_gin(data_mols)
	X = pt_encoder(X)
	X = X.detach().cpu().numpy()
	y = data.y.to_numpy()
	splits = [
		(
			np.where(data[f'split_{spl}'] == 'Train')[0],
			np.where(data[f'split_{spl}'] == 'Test')[0],
		)
		for spl in range(5)
		# first 5-fold CV splits are used for hyperparameter optimization
	]
	study = hyperopt(hyperparameters, X, y, splits)
	hyperopt_results[name] = save_study(hyperopt_dir, name, study)

# evaluate on next 20 5-fold CV splits (splits 5-24) using best hyperparameters from hyperparameter optimization
splits = (5, 105)
performance_results_path = EXPERIMENT_DIR / 'benchmark_results.npz'
performance_results = (
	load_nested_npz(performance_results_path)
	if performance_results_path.exists()
	else {}
)

# loop through Biogen datasets and evaluate performance of pre-trained GIN model with conventional atomic graph features
for name, data in biogen_data.items():
	if name in performance_results:
		print(f'Skipping {name} as it has already been processed.')
		continue
	data_mols = data.rdkit_mols.tolist()
	labels = data.y.to_numpy()
	hyperparameters = hyperopt_results[name]['best_params']
	performance_results[name] = {
		'MAE': np.zeros(100),
		'MSE': np.zeros(100),
		'MAPE': np.zeros(100),
		'R2': np.zeros(100),
		'Rho': np.zeros(100),
	}
	X = pt_gin(data_mols)
	X = pt_encoder(X)
	X = X.detach().cpu().numpy()
	for idx, split in enumerate(
		range(
			*splits,
		)
	):
		train_idx = np.where(data[f'split_{split}'] == 'Train')[0]
		test_idx = np.where(data[f'split_{split}'] == 'Test')[0]
		train_mols = [data_mols[i] for i in train_idx]
		test_mols = [data_mols[i] for i in test_idx]
		train_X = X[train_idx]
		train_y = labels[train_idx]
		test_X = X[test_idx]
		test_y = labels[test_idx]
		regression_model = lgb.LGBMRegressor(
			n_jobs=-1,
			verbose=-1,
			**hyperparameters,
		)
		feat_names = [f'feat_{i}' for i in range(train_X.shape[1])]
		regression_model.fit(train_X, train_y, feature_name=feat_names)
		pred_y = regression_model.predict(test_X)
		r2 = r2_score(test_y, pred_y)
		mae = mean_absolute_error(test_y, pred_y)
		mse = mean_squared_error(test_y, pred_y)
		mape = (
			mean_absolute_percentage_error(test_y[test_y != 0], pred_y[test_y != 0])
			* 100
		)
		rho, _ = pearsonr(test_y, pred_y)
		performance_results[name]['MAE'][idx] = mae
		performance_results[name]['MSE'][idx] = mse
		performance_results[name]['MAPE'][idx] = mape
		performance_results[name]['R2'][idx] = r2
		performance_results[name]['Rho'][idx] = rho
	save_nested_npz(performance_results_path, performance_results)
