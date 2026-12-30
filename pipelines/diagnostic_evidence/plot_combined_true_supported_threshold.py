"""Compare true-supported localization error counts under both rules."""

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
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/phosloc"))
from phosloc.dataset_palette import DATASET_COLORS

ROOT = DATA
SOURCE = ROOT / 'results/pairwise_diagnostic_information_v1/figure2_ef/E3_threshold_sensitivity.tsv'
OUTPUT = ROOT / 'Figure2_Individual_Plots/true_supported_error_threshold_sensitivity_combined'
XMAX = 19000
XTICKS = [0, 5000, 10000, 15000]


def main():
    with SOURCE.open(newline='') as table:
        counts = {row['dataset']: row for row in csv.DictReader(table, delimiter='\t')}
    centers = np.arange(2)
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(135 / 25.4, 72 / 25.4))
        fig.subplots_adjust(left=.19, right=.975, top=.82, bottom=.23)
        for index, (dataset, color) in enumerate(DATASET_COLORS.items()):
            values = [int(counts[dataset][rule]) for rule in ('original', 'stricter')]
            bars = ax.barh(centers + (index - .5) * .31, values, height=.25,
                           color=color, label=dataset)
            ax.bar_label(bars, labels=[f'{value:,}' for value in values], padding=4)
        ax.set(xlim=(0, XMAX), ylim=(1.46, -.46), xlabel='Reference-supported errors')
        ax.set_yticks(centers, ['Original rule', 'Stricter rule'])
        ax.set_xticks(XTICKS)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value / 1000:g}k' if value else '0'))
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncol=2, frameon=False)
        for suffix in ('.png', '.pdf', '.svg'):
            fig.savefig(OUTPUT.with_suffix(suffix), dpi=450, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
