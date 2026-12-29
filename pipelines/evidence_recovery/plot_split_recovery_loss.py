"""Draw the recovery/loss panels as one figure per dataset (SuppFigure3A/B).

Reads the frozen table recovery_loss_by_group.tsv; build.py and its outputs are untouched.
"""

import sys
from pathlib import Path
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

HERE = DATA / "Figure3_Figure4_TP_Definitions/Figure3_Stratification_and_Recovery"
OUT = DATA / "Figure3_Figure4_TP_Definitions/Figure3_Main_Plots"
GROUPS = ['G1', 'G2', 'G3', 'G4']
STRATEGIES = ['T', 'P', 'TP']
ROUTES = dict(zip(STRATEGIES, ['#3572A6', '#8962A9', '#76628B']))
PANELS = [('recovery', 'Recovery rate (%)', 'baseline_non_true_supported'),
          ('loss', 'Loss rate (%)', 'baseline_true_supported')]
TARGETS = {'PXD000138': 'SuppFigure3A', 'PXD031171': 'SuppFigure3B'}


def draw(table, dataset, stem, limits):
    fig, axes = plt.subplots(2, 1, figsize=(105/25.4, 125/25.4))
    fig.subplots_adjust(left=.155, right=.975, bottom=.21, top=.93, hspace=.58)
    rows = table.loc[dataset]
    x = np.arange(len(GROUPS))
    for ax, (endpoint, ylabel, denominator) in zip(axes, PANELS):
        for k, strategy in enumerate(STRATEGIES):
            values = rows.xs(strategy, level='strategy').loc[GROUPS, endpoint + '_pct'].to_numpy()
            xx = x + (k - 1) * .295
            ok = np.isfinite(values)
            ax.bar(xx[ok], values[ok], width=.24, color=ROUTES[strategy], zorder=2)
            for xc, value in zip(xx, values):
                ax.annotate(f'{value:.1f}' if np.isfinite(value) else 'NA',
                            (xc, value if np.isfinite(value) else 0),
                            xytext=(0, 3), textcoords='offset points',
                            ha='center', va='bottom', fontsize=7)
        counts = rows.xs('T', level='strategy').loc[GROUPS, denominator]
        ax.set(xlim=(-.5, 3.5), ylim=(0, limits[endpoint]), ylabel=ylabel)
        ax.set_xticks(x, [f'{g}\n{n:,}' for g, n in zip(GROUPS, counts)])
        ax.set_xlabel('Baseline group and eligible pair count', labelpad=4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(axis='y', color='#E6E6E6', linewidth=.5, zorder=0)
        ax.tick_params(length=2.5)
    axes[0].set_title(dataset, pad=7)
    fig.legend(handles=[Patch(facecolor=ROUTES[s], label=s) for s in STRATEGIES],
               loc='lower center', bbox_to_anchor=(.5, .004), ncol=3, frameon=False,
               handlelength=1.2, columnspacing=1.7)
    for suffix in ('.png', '.pdf'):
        fig.savefig(OUT / f'{stem}{suffix}', dpi=600, facecolor='white')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': .6})
    table = pd.read_csv(HERE / 'recovery_loss_by_group.tsv', sep='\t')
    table = table.loc[table.group.isin(GROUPS)].set_index(['dataset', 'group', 'strategy'])
    # same y-limits in both figures so the two datasets stay directly comparable
    limits = {e: min(100, max(5, np.ceil(table[e + '_pct'].max() * 1.12 / 5) * 5)) for e, _, _ in PANELS}
    # keep the axis ranges of the archived panels (recovery 0-60, loss 0-20) so the updated panels remain comparable
    assert all(table[e + '_pct'].max() * 1.12 <= limits_fixed for e, limits_fixed in [('recovery', 60), ('loss', 20)])
    limits = {'recovery': 60, 'loss': 20}
    OUT.mkdir(exist_ok=True)
    for dataset, stem in TARGETS.items():
        draw(table, dataset, stem, limits)


if __name__ == '__main__':
    main()
