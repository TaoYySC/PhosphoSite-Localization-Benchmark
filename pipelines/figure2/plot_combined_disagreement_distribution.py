"""Combine the two Figure 2 disagreement distributions on a shared axis."""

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
import numpy as np
import pandas as pd


ROOT = DATA
SOURCE = (ROOT / 'results/manuscript_figures/main/Figure2_SpectralEvidence'
          / 'two_dataset_v1/tables/localization_disagreement_by_dataset.csv')
OUTPUT = ROOT / 'Figure2_Individual_Plots/disagreement_distribution_combined'
DATASETS = ['PXD000138', 'PXD031171']
CLASS_COLORS = {
    'Full consensus': '#145A87',
    'Dominant consensus': '#73A8A3',
    'Partial disagreement': '#D8A847',
    'Strong disagreement': '#A64B22',
}


def main():
    counts = pd.read_csv(SOURCE)
    percentages = (counts.pivot(index='dataset', columns='disagreement_class', values='fraction')
                   .loc[DATASETS, list(CLASS_COLORS)] * 100)
    np.testing.assert_allclose(percentages.sum(axis=1), 100)

    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(135 / 25.4, 86 / 25.4))
        fig.subplots_adjust(left=.15, right=.64, bottom=.15, top=.94)
        x = np.arange(len(DATASETS))
        width = .38
        bottom = np.zeros(len(DATASETS))
        for category, color in CLASS_COLORS.items():
            values = percentages[category].to_numpy()
            ax.bar(x, values, width, bottom=bottom, color=color,
                   edgecolor='white', linewidth=.6, label=category)
            text_color = 'white' if category in ('Full consensus', 'Strong disagreement') else '#202B33'
            for center, y0, value in zip(x, bottom, values):
                middle = y0 + value / 2
                label = f'{value:.1f}'
                if value < 5:
                    ax.annotate(label, xy=(center + width / 2, middle), xytext=(11, 0),
                                textcoords='offset points', va='center', color='#202B33',
                                arrowprops={'arrowstyle': '-', 'color': '#59636A', 'lw': .65,
                                            'shrinkA': 2, 'shrinkB': 0})
                else:
                    ax.text(center, middle, label, ha='center', va='center', color=text_color)
            bottom += values
        ax.set(xlim=(-.48, 1.48), ylim=(0, 100), yticks=np.arange(0, 101, 20),
               ylabel='Common evaluable PSMs (%)')
        ax.set_xticks(x, DATASETS)
        ax.tick_params(axis='x', length=0, pad=6)
        ax.legend(loc='center left', bbox_to_anchor=(1.035, .5), frameon=False,
                  handlelength=1.35, handletextpad=.55, borderaxespad=0)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for text in fig.findobj(matplotlib.text.Text):
            if text.get_visible() and text.get_text():
                bounds = text.get_window_extent(renderer)
                assert 0 <= bounds.x0 <= bounds.x1 <= fig.bbox.width, text.get_text()
                assert 0 <= bounds.y0 <= bounds.y1 <= fig.bbox.height, text.get_text()
        for extension in ('.png', '.pdf', '.svg'):
            fig.savefig(OUTPUT.with_suffix(extension), dpi=450, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
