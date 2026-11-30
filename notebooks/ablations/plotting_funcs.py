import os
from itertools import combinations

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import PolyCollection
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from pingouin import compute_effsize
from scikit_posthocs import posthoc_tukey_hsd, posthoc_wilcoxon
from scipy import stats

IMG_SIZE_SCALE = float(os.environ.get('IMG_SIZE_SCALE', 1.0))


# render box around an axis
def render_box(
	fig,
	axes,
	boxstyle='round,pad=0.01',
	edgecolor='grey',
	linestyle='dotted',
	linewidth=float(2 * IMG_SIZE_SCALE),
	facecolor='none',
	zorder=10,
	**kwargs,
):
	positions = [ax.get_position() for ax in axes]
	renderer = fig.canvas.get_renderer()
	bboxes = [ax.get_tightbbox(renderer) for ax in axes]

	# convert bboxes from display (pixel) to figure coordinates
	positions = [bbox.transformed(fig.transFigure.inverted()) for bbox in bboxes]
	x0 = min(pos.x0 for pos in positions)
	y0 = min(pos.y0 for pos in positions)
	x1 = max(pos.x1 for pos in positions)
	y1 = max(pos.y1 for pos in positions)

	# create a FancyBboxPatch around the subplot
	box = FancyBboxPatch(
		(x0, y0),
		x1 - x0,
		y1 - y0,
		boxstyle=boxstyle,
		edgecolor=edgecolor,
		linestyle=linestyle,
		linewidth=linewidth,
		facecolor=facecolor,
		transform=fig.transFigure,
		zorder=zorder,
		**kwargs,
	)

	# add the patch to the figure
	fig.patches.append(box)


# flatten and nest dictionary functions
def flatten_dict(d, sep=','):
	"""
	Flatten a nested dictionary.
	"""
	flat_dict = {}
	for key, value in d.items():
		if isinstance(value, dict):
			for sub_key, sub_value in flatten_dict(value, sep=sep).items():
				flat_dict[f'{key}{sep}{sub_key}'] = sub_value
		else:
			flat_dict[key] = value
	return flat_dict


def renest_dict(d, sep=','):
	"""
	Renest a flattened dictionary.
	"""
	nested_dict = {}
	for key, value in d.items():
		parts = key.split(sep)
		current_level = nested_dict
		for part in parts[:-1]:
			if part not in current_level:
				current_level[part] = {}
			current_level = current_level[part]
		current_level[parts[-1]] = value
	return nested_dict


# rank-biserial correlation for effect size calculation of paired samples
def rank_biserial_correlation(arr_1, arr_2):
	"""
	Calculate the rank-biserial correlation coefficients.

	Based on:
	    Kerby, D. S. (2014). The simple difference formula: An approach to teaching nonparametric correlation.;
	    Cureton, E. E. (1956). Rank-biserial correlation.
	    Pingouin implementation: https://pingouin-stats.org/generated/pingouin.wilcoxon.html
	"""
	diff = arr_1 - arr_2
	ranks = stats.rankdata(np.abs(diff))
	r_sum = np.sum((diff != 0) * ranks)
	if r_sum == 0:
		return 0.0
	r_plus = np.sum((diff > 0) * ranks)
	rbc = (2 * r_plus) / r_sum - 1
	return rbc


# Effect size calculation
def calculate_effect_size(array_a, array_b, parametric=True):
	if parametric:
		effect = compute_effsize(array_a, array_b, eftype='cohen')
	else:
		# effect = cliffs_delta(array_a, array_b)[0]
		effect = rank_biserial_correlation(array_a, array_b)
	return effect


# calculating effect sizes between arrays
# returns dataframe of effect sizes
def calculate_pairwise_effect(arrays, parametric=True, names=None):
	out = np.zeros((len(arrays), len(arrays)))
	for i, j in combinations(range(len(arrays)), 2):
		effect = calculate_effect_size(arrays[i], arrays[j], parametric=parametric)
		out[i, j] = effect
		out[j, i] = -effect
	out = pd.DataFrame(out, columns=names, index=names)
	return out


# statistical tests for multiple comparisons
# returns p-values
def multi_comparisons_test(
	arrays, parametric=True, names=None, p_adjust='bonferroni', **kwargs
):
	if parametric:
		out = posthoc_tukey_hsd(arrays, p_adjust=p_adjust, **kwargs)
	else:
		# out = posthoc_dunn(arrays, p_adjust=p_adjust, **kwargs)
		out = posthoc_wilcoxon(arrays, p_adjust=p_adjust, **kwargs)
	if names:
		out = pd.DataFrame(out.to_numpy(), columns=names, index=names)
	return out


# turn pvalues into discrete interger representation
def discrete_pvalues(pvalues, boundaries=(0.05, 0.01, 0.001, 0.0001)):
	pvalues_discrete = np.zeros_like(pvalues)
	for bound in boundaries:
		pvalues_discrete[pvalues < bound] += 1
	return pvalues_discrete


# convert pvalue in * notation
def get_star(p):
	if p < 0.0001:
		return '****'
	elif p < 0.001:
		return '***'
	elif p < 0.01:
		return '**'
	elif p < 0.05:
		return '*'
	else:
		return 'ns'


def reorient(data, orientation='upper left', array=False):
	if isinstance(data, np.ndarray):
		data = pd.DataFrame(data)
		array = True
	if orientation == 'upper right':
		data = data
	elif orientation == 'upper left':
		data = data[data.columns[::-1]]
		data = data.T
	elif orientation == 'lower left':
		data = data.T
	elif orientation == 'lower right':
		data = data.reindex(data.index[::-1])
	else:
		raise ValueError(
			'Orientation must be one of `upper right`, `lower right`, `upper left`, `lower left`'
		)

	if array:
		data = data.to_numpy()
	return data


# plotting multiple comparisons similarity heatmap
def mcsim_plot(
	arrays,
	names,
	ax,
	parametric=False,
	vmax=1.0,
	pvalue_boundaries=(0.05, 0.01, 0.001, 0.0001),
	effect_cbar_ax=None,
	pval_cbar_ax=None,
	cbar_kws=None,
	annot_kws=None,
	orientation='upper left',
	cmap='vlag',
	xticks='top',
	yticks='left',
	x_pad=7,
	y_pad=2,
):
	cbar_kws = cbar_kws or {}
	annot_kws = annot_kws or {'size': int(12 * IMG_SIZE_SCALE)}
	effect_sizes = calculate_pairwise_effect(arrays, parametric=parametric, names=names)

	effect_sizes = reorient(effect_sizes, orientation)
	cbar_label_size = cbar_kws.pop('cbar_label_fontsize', int(18 * IMG_SIZE_SCALE))
	cbar_tick_size = cbar_kws.pop('cbar_tick_fontsize', int(16 * IMG_SIZE_SCALE))
	tick_length = cbar_kws.pop('tick_length', 10 * IMG_SIZE_SCALE)
	tick_width = cbar_kws.pop('tick_width', 2 * IMG_SIZE_SCALE)

	if effect_cbar_ax:
		effect_cbar = True
		cbar_kws['label'] = (
			"Cohen's d"
			if parametric
			else 'Rank-biserial correlation ($\\mathrm{r_{rb}}$) (Upper Triangle)'
		)  # "Cliff's $\\delta$" - older version

		effect_cbar_ax.tick_params(
			labelsize=cbar_tick_size, length=tick_length, width=tick_width
		)
		effect_cbar_ax.yaxis.label.set_size(cbar_label_size)
		effect_cbar_ax.xaxis.label.set_size(cbar_label_size)
		cbar_annot_fontsize = cbar_kws.pop(
			'cbar_annot_fontsize', int(20 * IMG_SIZE_SCALE)
		)
		if cbar_kws.get('orientation', 'vertical') == 'horizontal':
			if '_r' in cmap:
				loc, ha = ((1.0, 1.2), (0.0, 1.2)), ('right', 'left')
			else:
				loc, ha = ((0.0, 1.2), (1.0, 1.2)), ('left', 'right')
			effect_cbar_ax.text(
				*loc[0],
				'Favourable for x-axis',
				transform=effect_cbar_ax.transAxes,
				ha=ha[0],
				va='bottom',
				fontsize=cbar_annot_fontsize,
			)
			effect_cbar_ax.text(
				*loc[1],
				'Unfavourable for x-axis',
				transform=effect_cbar_ax.transAxes,
				ha=ha[1],
				va='bottom',
				fontsize=cbar_annot_fontsize,
			)
		else:
			if '_r' in cmap:
				loc, ha = ((0.0, 1.025), (0.0, -0.085)), ('center', 'center')
			else:
				loc, ha = ((0.0, -0.085), (0.0, 1.025)), ('center', 'center')
			effect_cbar_ax.text(
				*loc[0],
				'Favourable for x-axis',
				transform=effect_cbar_ax.transAxes,
				ha=ha[0],
				va='bottom',
				fontsize=cbar_annot_fontsize,
			)
			effect_cbar_ax.text(
				*loc[1],
				'Unfavourable for x-axis',
				transform=effect_cbar_ax.transAxes,
				ha=ha[1],
				va='bottom',
				fontsize=cbar_annot_fontsize,
			)

	else:
		effect_cbar = False

	mask = np.zeros_like(effect_sizes, dtype=bool)
	mask[np.tril_indices_from(mask)] = True
	mask[np.diag_indices_from(mask)] = True
	mask = reorient(mask, orientation)
	sns.heatmap(
		effect_sizes,
		mask=mask,
		annot=True,
		fmt='.3f',
		cmap=cmap,
		cbar=effect_cbar,
		vmax=vmax,
		vmin=-vmax,
		ax=ax,
		cbar_ax=effect_cbar_ax,
		cbar_kws=cbar_kws,
		annot_kws=annot_kws,
	)
	pvalues = multi_comparisons_test(arrays, parametric=parametric, names=names)
	pvalues = reorient(pvalues, orientation)

	mask = np.zeros_like(pvalues, dtype=bool)
	mask[np.triu_indices_from(mask)] = True
	mask[np.diag_indices_from(mask)] = True
	mask = reorient(mask, orientation)

	pval_annots = np.empty_like(pvalues).astype(str)
	for i in range(pvalues.shape[0]):
		for j in range(pvalues.shape[1]):
			if mask[i, j]:
				pval_annots[i, j] = ''
			else:
				p = pvalues.iloc[i, j]
				pval_annots[i, j] = get_star(p)

	pvalues = discrete_pvalues(pvalues, pvalue_boundaries)

	# colors = sns.color_palette("rocket_r", n_colors=(len(pvalue_boundaries)-1))
	colors = sns.color_palette('rocket_r', n_colors=(len(pvalue_boundaries)))
	# colors.insert(0, "#d3d3d3")
	colors.insert(0, '#ffffff')

	if effect_cbar:
		effect_cbar_ax.spines['outline'].set_linewidth(0.3)
		effect_cbar_ax.spines['outline'].set_edgecolor('black')

	if pval_cbar_ax:
		pval_cbar = True
		cbar_label = (
			"Tukey's HSD p-values"
			if parametric
			else 'Wilcoxon signed-rank test p-values (Lower Triangle)'
		)
		cbar_kws['label'] = cbar_label
	else:
		pval_cbar = False

	sns.heatmap(
		pvalues,
		mask=mask,
		cmap=colors,
		cbar=pval_cbar,
		ax=ax,
		# vmin=-0.5, vmax=len(pvalue_boundaries)-0.5,
		vmin=-0.5,
		vmax=len(pvalue_boundaries) + 0.5,
		cbar_ax=pval_cbar_ax,
		cbar_kws=cbar_kws,
		annot=pval_annots,
		annot_kws=annot_kws,
		fmt='',
	)
	if pval_cbar:
		pval_cbar_ax.tick_params(
			labelsize=cbar_tick_size, length=tick_length, width=tick_width
		)
		pval_cbar_ax.yaxis.label.set_size(cbar_label_size)
		pval_cbar_ax.xaxis.label.set_size(cbar_label_size)
		pval_cbar_ax.spines['outline'].set_linewidth(0.3)
		pval_cbar_ax.spines['outline'].set_edgecolor('black')

		cbar_labels = [f'p-value > {pvalue_boundaries[0]}']
		# for i in range(1, len(pvalue_boundaries)):
		for i in range(len(pvalue_boundaries)):
			label = f'p-value < {pvalue_boundaries[i]}'
			cbar_labels.append(label)
		if cbar_kws.get('orientation', 'vertical') == 'horizontal':
			pval_cbar_ax.set_xticks(
				# ticks=[i for i in range(len(pvalue_boundaries))],
				ticks=[i for i in range(len(pvalue_boundaries) + 1)],
				labels=cbar_labels,
				fontsize=cbar_tick_size,
			)
		else:
			pval_cbar_ax.set_yticks(
				# ticks=[i for i in range(len(pvalue_boundaries))],
				ticks=[i for i in range(len(pvalue_boundaries) + 1)],
				labels=cbar_labels,
				fontsize=cbar_tick_size,
			)

	if yticks == 'right':
		ax.yaxis.tick_right()
	if xticks == 'top':
		ax.xaxis.tick_top()

	# add diagonal line
	n = pvalues.shape[0]
	ax.plot([0, n], [n, 0], color='black', linewidth=0.8)

	ax.tick_params(
		axis='y',
		which='both',
		length=0,
		pad=y_pad,
	)
	ax.tick_params(
		axis='x',
		which='both',
		length=0,
		pad=x_pad,
	)
	ax.set_xticklabels(effect_sizes.columns, rotation=0, va='top', ha='center')
	ax.set_yticklabels(effect_sizes.index, rotation=0, va='center', ha='right')

	return ax


def get_best_method(df, dataset, metric, direction='max'):
	df_subset = df[['Method', metric]]
	df_subset = df_subset[df.Dataset == dataset]
	df_subset = df_subset.groupby('Method').mean()
	if direction == 'max':
		return df_subset.idxmax().iloc[0]
	elif direction == 'min':
		return df_subset.idxmin().iloc[0]
	else:
		raise ValueError("Direction must be 'max' or 'min'")


# check whether array contains only 1 unique value
# for MCC edge case with all 0s
def check_unique(df, dataset, metric, method):
	df_subset = df[metric][(df['Dataset'] == dataset) & (df['Method'] == method)]
	return len(df_subset.unique()) > 1


# add hatches to best method by mean
def add_hatches(df, metric, ax, hatch='///', direction='max'):
	patches = [i for i in ax.get_children() if isinstance(i, PolyCollection)]
	count = 0
	best_methods_dict = {}
	for dataset, group in df.groupby('Dataset', sort=False):
		best_method = get_best_method(df, dataset, metric, direction=direction)
		best_methods_dict[dataset] = best_method
		for method in group['Method'].unique():
			if check_unique(df, dataset, metric, method):
				if method == best_method:
					facecolor = patches[count].get_facecolor()[0]
					rgb = facecolor[:3]
					brightness = np.sqrt(
						0.299 * rgb[0] ** 2 + 0.587 * rgb[1] ** 2 + 0.114 * rgb[2] ** 2
					)
					color = 'lightgray' if brightness < 0.5 else 'black'
					path = patches[count].get_paths()[0]
					transform = patches[count].get_transform()

					# remove hatch from original
					patches[count].set_hatch(None)

					# create new patch with just the hatch
					hatch_patch = PathPatch(
						path,
						transform=transform,
						facecolor='none',
						edgecolor=color,
						hatch=hatch,
						linewidth=0.0,
						rasterized=True,
					)
					ax.add_patch(hatch_patch)
				count += 1
	return ax, best_methods_dict


class HandlerVectorHatch(HandlerPatch):
	"""Legend swatch with hatch drawn as clipped vector lines (no PDF tiling pattern)."""

	def __init__(self, spacing=None, **kw):
		super().__init__(**kw)
		# gap between hatch lines, in points; None = match matplotlib's own hatch density
		# (matplotlib: 6 lines per "/" or "\\" per inch, offset along the diagonal -> 2*72/(6n) pt apart horizontally)
		self.spacing = spacing

	def create_artists(
		self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
	):
		x0, y0 = -xdescent, -ydescent
		rect = Rectangle(
			(x0, y0),
			width,
			height,
			transform=trans,
			facecolor=orig_handle.get_facecolor(),
			edgecolor='none',
		)
		border = Rectangle(
			(x0, y0),
			width,
			height,
			transform=trans,
			facecolor='none',
			edgecolor=orig_handle.get_edgecolor(),
			linewidth=orig_handle.get_linewidth(),
		)
		hatch = orig_handle.get_hatch() or ''
		if not hatch:
			return [rect, border]
		forward = '\\' not in hatch
		n_slashes = max(hatch.count('/') + hatch.count('\\'), 1)
		spacing = (
			self.spacing if self.spacing is not None else 2 * 72.0 / (6 * n_slashes)
		)
		lines = []
		for c in np.arange(-height, width + height, spacing):
			xs = [x0 + c, x0 + c + height] if forward else [x0 + c + height, x0 + c]
			ln = Line2D(
				xs,
				[y0, y0 + height],
				transform=trans,
				color=orig_handle.get_edgecolor(),
				linewidth=matplotlib.rcParams['hatch.linewidth'],
			)
			ln.set_clip_path(rect)
			lines.append(ln)
		return [rect, *lines, border]


# get the x axis position for each violin
def get_violin_pos(
	df,
	violin_width=0.8,
):
	group_names = df['Dataset'].unique()
	hue_names = df['Method'].unique()
	n_hues = len(hue_names)

	# get original tick positions
	group_positions = np.arange(len(group_names))

	# get hue width offsets
	hue_offsets = np.linspace(
		violin_width * (-1 + 1 / n_hues) / 2,
		violin_width * (1 - 1 / n_hues) / 2,
		n_hues,
	)

	# build mapping from (group, hue) to x-axis pos
	violin_pos = {
		(group, hue): group_positions[list(group_names).index(group)]
		+ hue_offsets[list(hue_names).index(hue)]
		for group in group_names
		for hue in hue_names
	}
	return violin_pos


# get pvalue pairs between the best method and all other approaches
def get_pvalue_pairs(
	pvalues,
	best_methods,
):
	annots = []
	for dataset in pvalues:
		inner_annots = []
		pvalues_subset = pvalues[dataset]
		columns = pvalues_subset.columns
		best_method = best_methods[dataset]
		best_method_loc = columns.get_loc(best_method)
		for method in pvalues_subset.columns:
			if method == best_method:
				continue
			distance = np.abs(best_method_loc - columns.get_loc(method))
			pval = pvalues_subset.loc[best_method, method]
			pval = float(pval)
			inner_annots.append(
				((dataset, best_method), (dataset, method), pval, distance)
			)
		inner_annots = list(sorted(inner_annots, key=lambda x: x[-1]))

		annots.extend(inner_annots)
	return annots


# add line between violins for significance annotation
def add_sig_line(
	ax,
	x1,
	x2,
	y,
	pvalue,
	line_height,
	text_pad,
	line_width=1.5,
	fontsize=12,
	max_multiplier=1.075,
):

	annot = get_star(pvalue)
	padding = 0 if annot == 'ns' else text_pad

	ax.plot(
		[x1, x1, x2, x2], [y, y + line_height, y + line_height, y], lw=line_width, c='k'
	)
	text_obj = ax.text(
		(x1 + x2) * 0.5,
		y + line_height + padding,
		annot,
		ha='center',
		va='bottom',
		color='k',
		fontsize=fontsize,
	)
	fig = ax.get_figure()
	renderer = fig.canvas.get_renderer()
	bbox_pixels = text_obj.get_window_extent(renderer=renderer)
	bbox_data = bbox_pixels.transformed(ax.transData.inverted())
	y_min, y_max = ax.get_ylim()
	if bbox_data.ymax > y_max * 1.05:
		ax.set_ylim(top=bbox_data.ymax * max_multiplier)

	return ax


# plot all significance annotation on an axis
def significance_annots(
	df,
	pvalues,
	best_methods,
	metric,
	ax,
	violin_width=0.8,
	max_pad=1.0,
	line_height=0.01,
	line_gap=0.01,
	text_pad=0.01,
	line_width=2.0 * IMG_SIZE_SCALE,
	log_scale=False,
	fontsize=18,
	max_multiplier=1.075,
):
	fontsize = fontsize * IMG_SIZE_SCALE
	violin_pos = get_violin_pos(
		df,
		violin_width=violin_width,
	)
	pvalue_pairs = get_pvalue_pairs(pvalues, best_methods)
	group_ymax = df.groupby('Dataset')[metric].max().to_dict()
	group_steps = {}
	for (dset_1, method_1), (dset_2, method_2), pvalue, _ in pvalue_pairs:
		step = group_steps.get(dset_1, 0)
		x1 = violin_pos[(dset_1, method_1)]
		x2 = violin_pos[(dset_2, method_2)]
		if log_scale:
			y_max = group_ymax[dset_1] * max_pad
			y = y_max * (1 + line_gap) ** (step + 1)
			h = y * line_height
			padding = y * text_pad

		else:
			y_max = group_ymax[dset_1] + (max_pad - 1)
			y = y_max + line_gap * step
			h = line_height
			padding = text_pad

		add_sig_line(
			ax=ax,
			x1=x1,
			x2=x2,
			y=y,
			pvalue=pvalue,
			line_height=h,
			text_pad=padding,
			line_width=line_width,
			fontsize=fontsize,
			max_multiplier=max_multiplier,
		)
		group_steps[dset_1] = step + 1


# plot a violin with significance values
def violin_plot(
	df,
	metric,
	ax,
	colors=None,
	pvalues=None,
	inner=None,
	violin_width=0.8,
	log_scale=False,
	sig_kwargs=None,
	sep_line=None,
	hatch='///',
	direction='max',
	**kwargs,
):
	sig_kwargs = sig_kwargs or {
		'color': 'grey',
		'lw': 1 * IMG_SIZE_SCALE,
		'linestyle': '--',
	}
	sep_line = sep_line or None
	metric_name = metric
	ax = sns.violinplot(
		df,
		x='Dataset',
		y=metric_name,
		hue='Method',
		ax=ax,
		palette=colors,
		density_norm='width',
		inner=inner,
		width=violin_width,
		log_scale=log_scale,
		**kwargs,
	)
	ax, best_methods = add_hatches(df, metric, ax, hatch=hatch, direction=direction)
	if pvalues is not None:
		pvalues = pvalues[metric]
		significance_annots(
			df,
			pvalues,
			best_methods,
			metric_name,
			ax,
			violin_width=violin_width,
			log_scale=log_scale,
			**sig_kwargs,
		)
	if sep_line is not None:
		for i in range(len(df['Dataset'].unique()) - 1):
			ax.axvline(i + 0.5, **sep_line)
	return ax
