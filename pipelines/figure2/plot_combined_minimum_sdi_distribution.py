"""Compare minimum pairwise SDI counts on one figure with a shared legend."""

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
import numpy as np
import pandas as pd

ROOT = DATA
SOURCE = (ROOT / 'results/manuscript_figures/main/Figure2_SpectralEvidence'
          / 'two_dataset_v1/tables/D3_minimum_pairwise_sdi_distribution.csv')
OUTPUT = ROOT / 'Figure2_Individual_Plots/minimum_pairwise_sdi_count_distribution_combined'
DATASETS = ('PXD000138', 'PXD031171')
CLASSES = ('Full consensus', 'Dominant consensus', 'Partial disagreement', 'Strong disagreement')
BIN_COLORS = {'1–2': '#8C6BB1', '3–4': '#A8C4DA', '≥5': '#D7E4EF'}
INK = '#202B33'


def main():
    data = pd.read_csv(SOURCE, dtype={'minimum_sdi_bin': str})
    with plt.rc_context({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK}):
        fig, ax = plt.subplots(figsize=(170 / 25.4, 88 / 25.4))
        fig.subplots_adjust(left=.14, right=.98, bottom=.12, top=.80)
        fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in BIN_COLORS.items()],
                   title='Minimum pairwise SDIs', loc='upper center', bbox_to_anchor=(.56, .995),
                   ncol=3, frameon=False, handlelength=1.5)
        fig.text(.56, .835, f'{DATASETS[0]} (left)     {DATASETS[1]} (right)', ha='center')
        centers = np.arange(len(CLASSES))
        for index, dataset in enumerate(DATASETS):
            x = centers + (index - .5) * .35
            subset = data[data.dataset.eq(dataset)]
            counts = subset.pivot(index='disagreement_class', columns='minimum_sdi_bin',
                                  values='psms').loc[list(CLASSES), ['0', *BIN_COLORS]]
            totals = counts.sum(axis=1)
            percentages = counts.div(totals, axis=0) * 100
            bottom = np.zeros_like(x, dtype=float)
            for label, color in BIN_COLORS.items():
                heights = percentages[label].to_numpy()
                ax.bar(x, heights, width=.30, bottom=bottom, color=color,
                       edgecolor='white', linewidth=.45)
                for pos, start, height in zip(x, bottom, heights):
                    ax.text(pos, start + height / 2, f'{height:.0f}%', ha='center', va='center',
                            color='white' if label == '1–2' else INK)
                bottom += heights
            np.testing.assert_allclose(bottom + percentages['0'], 100)
        ax.set(xlim=(-.53, 3.53), ylim=(0, 100), yticks=np.arange(0, 101, 20),
               ylabel='PSMs (%)')
        ax.set_xticks(centers, [label.split()[0] for label in CLASSES])
        for suffix in ('.png', '.pdf', '.svg'):
            fig.savefig(OUTPUT.with_suffix(suffix), dpi=450, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
