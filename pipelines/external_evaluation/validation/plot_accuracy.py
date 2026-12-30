"""Redraw the archived accuracy comparisons for T, P and TP."""

import sys
from pathlib import Path
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA as DATA_ROOT

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

OUT = DATA_ROOT / "Figure4_G2_G3"
ROOT = DATA_ROOT
ARCHIVE = ROOT / 'results/manuscript_figures/main/Figure4_Condition_Dependent_Information_Utilization'
TABLES = ARCHIVE / 'publication_checks/all_native_single_source'
MAIN = OUT / 'Main_Figure4'
SUPPLEMENT = OUT / 'Supplementary_Figure4'
DATA = OUT / 'source_data'
METHODS = ('AScorePro', 'Andromeda', 'DeepFLR', 'DeepMS2', 'DeepRescore2',
           'LuciPHOr2', 'PTMProphet', 'PhosSight', 'PhosphoRS')
STRATEGIES = ('T', 'P', 'TP')
EXPECTED = {('PXD000138', 'G2'): 598, ('PXD000138', 'G3'): 1910,
            ('PXD031171', 'G2'): 836, ('PXD031171', 'G3'): 1218}
GRAY, BLUE, ORANGE = '#727D86', '#2679A8', '#B55A32'
STYLE = {'font.family': 'DejaVu Sans', 'font.weight': 'normal', 'font.size': 9,
         'axes.titleweight': 'normal', 'axes.labelweight': 'normal', 'figure.titleweight': 'normal',
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7,
         'pdf.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'}


def read_archive():
    results = pd.concat([pd.read_csv(TABLES / name) for name in
                         ('paired_accuracy.csv', 'paired_two_source_accuracy.csv')], ignore_index=True)
    selected = results[results.source.isin(STRATEGIES)].copy()
    assert not selected.duplicated(['dataset', 'group', 'method', 'source']).any()
    assert set(selected.method) == set(METHODS)
    assert len(selected) == len(EXPECTED) * len(METHODS) * len(STRATEGIES)
    assert selected.groupby(['dataset', 'group']).n.first().to_dict() == EXPECTED
    assert selected.groupby(['dataset', 'group']).n.nunique().eq(1).all()
    assert selected.groupby(['dataset', 'group', 'method']).original_accuracy.nunique().eq(1).all()
    np.testing.assert_allclose(selected.original_accuracy + selected.gain, selected.accuracy)
    np.testing.assert_allclose(selected.gain * selected.n, selected.rescue - selected.damage, atol=1e-10)
    return selected


def export(fig, path):
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'), dpi=600)
    plt.close(fig)


def signed(value, decimals=2):
    label = f'{value:+.{decimals}f}' if value else f'{value:.{decimals}f}'
    return label.replace('-', '\N{MINUS SIGN}')


def foreground(color):
    rgb = np.asarray(color[:3])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return 'white' if linear @ [.2126, .7152, .0722] < .179 else 'black'


def draw_heatmap(ax, rows, norm, cmap):
    values = rows.pivot(index='method', columns='source', values='gain').loc[list(METHODS), list(STRATEGIES)] * 100
    original = rows.groupby('method').original_accuracy.first()
    ax.set(xlim=(-1.86, 4), ylim=(9, -.55))
    ax.set_axis_off()
    for column, title in enumerate(('Original', *STRATEGIES)):
        ax.text(column + .5, -.29, title, ha='center', va='center', fontsize=10)
    for row, method in enumerate(METHODS):
        ax.text(-1.86, row + .5, {'Andromeda': 'MaxQuant', 'DeepMS2': 'DeepMS2-phospho'}.get(method, method), va='center')
        ax.text(.5, row + .5, f'{original.at[method]:.2%}', va='center', ha='center')
        for column, strategy in enumerate(STRATEGIES, 1):
            value = values.at[method, strategy]
            color = cmap(norm(value))
            cell = FancyBboxPatch((column + .023, row + .052), .954, .896,
                                  boxstyle='round,pad=0,rounding_size=.042',
                                  facecolor=color, edgecolor='none')
            ax.add_patch(cell)
            ax.text(column + .5, row + .5, signed(value), va='center', ha='center', color=foreground(color))


def plot_heatmap(rows, dataset, group, norm, cmap):
    fig, ax = plt.subplots(figsize=(6.1, 4.15))
    fig.subplots_adjust(left=.07, right=.955, bottom=.218, top=.843)
    draw_heatmap(ax, rows, norm, cmap)
    fig.text(.07, .935, f'{dataset} · {group}  |  n = {EXPECTED[dataset, group]:,}', fontsize=12)
    color_ax = fig.add_axes([.505, .125, .424, .024])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_ax,
                            orientation='horizontal', ticks=[-15, -10, -5, 0, 20, 40, 65],
                            format=FuncFormatter(lambda value, _: signed(value, 0)))
    colorbar.outline.set_visible(False)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor('face')
    colorbar.solids.set_linewidth(.25)
    colorbar.ax.tick_params(length=2, labelsize=8)
    colorbar.set_label('Paired localization accuracy change (pp)', labelpad=5)
    export(fig, MAIN / f'Fig4A_localization_accuracy_{dataset}_{group}')


def plot_combined_heatmap(results, norm, cmap):
    """One heatmap with a shared method axis and four narrowly separated dataset/group blocks."""
    block_width, block_gap = 4, .32
    fig, ax = plt.subplots(figsize=(12.8, 4.7))
    fig.subplots_adjust(left=.085, right=.995, top=.93, bottom=.16)
    total = 4 * block_width + 3 * block_gap
    ax.set(xlim=(-1.62, total), ylim=(len(METHODS), -2.35))
    ax.set_axis_off()
    for row, method in enumerate(METHODS):
        ax.text(-1.62, row + .5, {'Andromeda': 'MaxQuant', 'DeepMS2': 'DeepMS2-phospho'}.get(method, method), va='center')
    for block, ((dataset, group), rows) in enumerate(results.groupby(['dataset', 'group'], sort=True)):
        offset = block * (block_width + block_gap)
        values = rows.pivot(index='method', columns='source', values='gain').loc[
            list(METHODS), list(STRATEGIES)] * 100
        original = rows.groupby('method').original_accuracy.first()
        for column, title in enumerate(('Original', *STRATEGIES)):
            ax.text(offset + column + .5, -.42, title, ha='center', va='center', fontsize=10)
        ax.text(offset + block_width / 2, -1.05, f'{group}  |  n = {EXPECTED[dataset, group]:,}',
                ha='center', va='center', fontsize=10)
        if block % 2 == 0:
            left, right = offset, offset + 2 * block_width + block_gap
            ax.plot([left + .2, right - .2], [-1.42, -1.42], color='#9AA3AB', lw=.6, clip_on=False)
            ax.text((left + right) / 2, -1.82, dataset, ha='center', va='center', fontsize=10.5)
        for row, method in enumerate(METHODS):
            ax.text(offset + .5, row + .5, f'{original.at[method]:.2%}', va='center', ha='center')
            for column, strategy in enumerate(STRATEGIES, 1):
                value = values.at[method, strategy]
                color = cmap(norm(value))
                ax.add_patch(FancyBboxPatch((offset + column + .023, row + .052), .954, .896,
                                            boxstyle='round,pad=0,rounding_size=.042',
                                            facecolor=color, edgecolor='none'))
                ax.text(offset + column + .5, row + .5, signed(value), va='center', ha='center',
                        color=foreground(color))
    color_ax = fig.add_axes([.38, .085, .25, .03])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_ax,
                       orientation='horizontal', ticks=[-15, -10, -5, 0, 20, 40, 65],
                       format=FuncFormatter(lambda value, _: signed(value, 0)))
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor('face')
    bar.ax.tick_params(length=2, labelsize=8)
    bar.set_label('Paired localization accuracy change (pp)', labelpad=4)
    export(fig, MAIN / 'Fig4A_localization_accuracy_combined')


def best_accuracy(results):
    best = []
    for (dataset, group), rows in results.groupby(['dataset', 'group'], sort=True):
        original = rows[['method', 'original_accuracy']].drop_duplicates()
        first = original.sort_values(['original_accuracy', 'method'], ascending=[False, True]).iloc[0]
        last = rows.sort_values(['accuracy', 'method', 'source'], ascending=[False, True, True]).iloc[0]
        best.append(dict(dataset=dataset, group=group, n=EXPECTED[dataset, group],
                         original_method=first.method, original_accuracy=first.original_accuracy,
                         enhanced_method=last.method, enhanced_source=last.source, enhanced_accuracy=last.accuracy,
                         difference_pp=100 * (last.accuracy - first.original_accuracy),
                         original_ties=int(original.original_accuracy.eq(first.original_accuracy).sum()),
                         enhanced_ties=int(rows.accuracy.eq(last.accuracy).sum())))
    return pd.DataFrame(best)


def plot_best(best):
    fig, axes = plt.subplots(2, 2, sharey=True, figsize=(7.6, 5.45))
    fig.subplots_adjust(left=.11, right=.98, bottom=.17, top=.92, wspace=.19, hspace=.53)
    for ax, row in zip(axes.flat, best.itertuples(index=False)):
        values = 100 * np.array([row.original_accuracy, row.enhanced_accuracy])
        bars = ax.bar([0, 1], values, width=.55, color=[GRAY, BLUE], zorder=2)
        ax.bar_label(bars, labels=[f'{value:.2f}%' for value in values], padding=3)
        ax.set(xlim=(-.57, 1.57), ylim=(0, 100), yticks=np.arange(0, 101, 20))
        names = {'Andromeda': 'MaxQuant', 'DeepMS2': 'DeepMS2-phospho'}
        ax.set_xticks([0, 1], [names.get(row.original_method, row.original_method),
                               f"{names.get(row.enhanced_method, row.enhanced_method)} + {row.enhanced_source}"])
        ax.set_title(f'{row.dataset} · {row.group}  ({signed(row.difference_pp)} pp)', fontsize=10, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E6EAEE', linewidth=.55)
        ax.tick_params(length=3)
    fig.supylabel('Strict localization accuracy (%)', x=.026)
    fig.legend(handles=[Patch(color=GRAY, label='Best original'), Patch(color=BLUE, label='Best enhanced')],
               loc='lower center', bbox_to_anchor=(.53, .028), ncol=2, frameon=False)
    export(fig, MAIN / 'Fig4D_best_localization_accuracy_G2_G3')


def main():
    results = read_archive()
    best = best_accuracy(results)
    results.to_csv(DATA / 'Fig4A_archived_accuracy.tsv', sep='\t', index=False)
    best.to_csv(DATA / 'Fig4D_best_accuracy.tsv', sep='\t', index=False)
    assert results.gain.between(-.15, .65).all()
    norm = TwoSlopeNorm(vmin=-15, vcenter=0, vmax=65)
    cmap = LinearSegmentedColormap.from_list('gain', ['#BD6654', '#F7F7F7', '#226B98'])
    with plt.rc_context(STYLE):
        for (dataset, group), rows in results.groupby(['dataset', 'group'], sort=True):
            plot_heatmap(rows, dataset, group, norm, cmap)
        combined_cmap = LinearSegmentedColormap.from_list(
            'combined_gain', ['#226B98', '#FFFFFF', '#BD6654'], N=257)
        plot_combined_heatmap(results, norm, combined_cmap)
        plot_best(best)
    print(best.to_string(index=False))


if __name__ == '__main__':
    main()
