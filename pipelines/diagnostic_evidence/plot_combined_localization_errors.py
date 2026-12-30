"""Plot the two datasets' Top-1 localization error compositions by method."""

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
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = DATA
SOURCE = ROOT / 'results/pairwise_diagnostic_information_v1/figure2_ef/F_method_counts.tsv'
OUTPUT = ROOT / 'Figure2_Individual_Plots/localization_errors_by_diagnostic_evidence_combined'
DATASETS = ('PXD000138', 'PXD031171')
METHODS = ('PhosphoRS', 'AScorePro', 'PTMProphet', 'LuciPHOr2', 'DeepFLR',
           'DeepMS2-phospho', 'PhosSight', 'DeepRescore2', 'MaxQuant')
HEIGHT_MM = 142
COLORS = {'No observed SDIs': '#A8ADB3', 'Insufficient or ambiguous': '#D7E4EF',
          'Alternative-supported': '#A64B22', 'True-supported': '#145A87'}


def main():
    counts = pd.read_csv(SOURCE, sep='\t').set_index(['dataset', 'Method', 'category'])
    with plt.rc_context({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(170 / 25.4, HEIGHT_MM / 25.4))
        fig.subplots_adjust(left=.19, right=.97, bottom=.176, top=.866)
        centers = np.arange(len(METHODS))
        for index, dataset in enumerate(DATASETS):
            rows = counts.loc[dataset]
            positions = centers + (index - .5) * .37
            true = rows.xs('True-supported', level='category').loc[list(METHODS)]
            categories = rows.n.unstack().loc[list(METHODS), list(COLORS)]
            np.testing.assert_array_equal(categories.sum(axis=1), true.wrong_total)
            percentages = categories.div(true.wrong_total, axis=0) * 100
            left = np.zeros(len(METHODS))
            for category, color in COLORS.items():
                values = percentages[category].to_numpy()
                ax.barh(positions, values, left=left, height=.31, color=color,
                        edgecolor='white', linewidth=.35,
                        label=('Reference-supported' if category == 'True-supported' else category) if index == 0 else None)
                left += values
        ax.set(xlim=(0, 100), ylim=(len(METHODS)-.5, -.5),
               xlabel='Share of unique Top-1 errors', xticks=[0, 25, 50, 75, 100])
        ax.set_yticks(centers, METHODS)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        fig.text(.5, .955, 'PXD000138 (top)  /  PXD031171 (bottom)', ha='center', fontsize=9)
        fig.legend(*ax.get_legend_handles_labels(), loc='lower center',
                   bbox_to_anchor=(.5, .025), ncol=2, frameon=False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for text in fig.findobj(matplotlib.text.Text):
            if text.get_visible() and text.get_text():
                bounds = text.get_window_extent(renderer)
                assert fig.bbox.contains(*bounds.p0) and fig.bbox.contains(*bounds.p1), text.get_text()
        for suffix in ('.png', '.pdf', '.svg'):
            fig.savefig(OUTPUT.with_suffix(suffix), dpi=450, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
