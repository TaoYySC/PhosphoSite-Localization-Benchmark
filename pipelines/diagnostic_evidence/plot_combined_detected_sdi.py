"""Compare detected and undetected SDI identities across both datasets."""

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

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from pipelines.diagnostic_evidence.plot_combined_disagreement_distribution import CLASS_COLORS, DATASETS, ROOT

SOURCE = (ROOT / 'results/manuscript_figures/main/Figure2_SpectralEvidence'
          / 'two_dataset_v1/tables/E2_detected_undetected_sdi.csv')
OUTPUT = ROOT / 'Figure2_Individual_Plots/detected_vs_undetected_sdi_combined'
UNDETECTED = '#D3D3D3'


def main():
    counts = pd.read_csv(SOURCE).set_index(['dataset', 'disagreement_class'])
    assert (counts.detected + counts.undetected).equals(counts.theoretical)
    centers = np.arange(len(CLASS_COLORS))
    colors = list(CLASS_COLORS.values())
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(170 / 25.4, 86 / 25.4))
        fig.subplots_adjust(left=.105, right=.98, bottom=.13, top=.79)
        fig.text(.54, .85, f'{DATASETS[0]} (left)     {DATASETS[1]} (right)', ha='center')
        for index, dataset in enumerate(DATASETS):
            positions = centers + (index - .5) * .35
            group = counts.loc[dataset].loc[list(CLASS_COLORS)]
            detected = 100 * group.detected / group.theoretical
            ax.bar(positions, detected, width=.30, color=colors)
            ax.bar(positions, 100 - detected, width=.30, bottom=detected, color=UNDETECTED)
            for category_index, (position, value) in enumerate(zip(positions, detected)):
                ax.text(position, value / 2, f'{value:.1f}%', ha='center', va='center',
                        color='white' if category_index in (0, 3) else '#202B33')
        ax.set(xlim=(-.53, 3.53), ylim=(0, 100), yticks=np.arange(0, 101, 20),
               ylabel='SDI identities (%)')
        ax.set_xticks(centers, [category.split()[0] for category in CLASS_COLORS])
        detected_key = tuple(Patch(facecolor=color) for color in colors)
        fig.legend([detected_key, Patch(facecolor=UNDETECTED)], ['Detected', 'Undetected'],
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=.08)},
                   ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(.54, .98),
                   handlelength=3)
        for extension in ('.png', '.pdf', '.svg'):
            fig.savefig(OUTPUT.with_suffix(extension), dpi=450, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
