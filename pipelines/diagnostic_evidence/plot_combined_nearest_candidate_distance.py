"""Plot nearest candidate distance for both datasets on one violin figure."""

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

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/phosloc"))
from phosloc.dataset_palette import DATASET_COLORS

ROOT = DATA
SOURCE = (ROOT / 'results/manuscript_figures/main/Figure2_SpectralEvidence'
          / 'intrinsic_experimental_reconstruction_20261204/tables/D1_candidate_distance_psm.csv')
OUTPUT = ROOT / 'Figure2_Individual_Plots/nearest_candidate_distance_combined'
DATASETS = ('PXD000138', 'PXD031171')
CLASSES = ('Full consensus', 'Dominant consensus', 'Partial disagreement', 'Strong disagreement')
SHORT = ('Full', 'Dominant', 'Partial', 'Strong')


def main():
    frame = pd.read_csv(SOURCE)
    frame = frame[frame.dataset.isin(DATASETS)].copy()
    centers = np.arange(len(CLASSES))
    spacing = 0.36
    width = 0.28
    ymax = float(frame.nearest_candidate_distance.max()) + 1

    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(135 / 25.4, 86 / 25.4))
        fig.subplots_adjust(left=.126, right=.975, bottom=.15, top=.85)
        for index, dataset in enumerate(DATASETS):
            positions = centers + (index - 0.5) * spacing
            values = [frame.loc[frame.dataset.eq(dataset) & frame.disagreement_class.eq(level),
                                'nearest_candidate_distance'].to_numpy()
                      for level in CLASSES]
            color = DATASET_COLORS[dataset]
            violins = ax.violinplot(values, positions=positions, showextrema=False, widths=width)
            for body in violins['bodies']:
                body.set_facecolor(color)
                body.set_alpha(1)
                body.set_edgecolor('black')
                body.set_linewidth(0.6)
            boxes = ax.boxplot(values, positions=positions, widths=.12, showfliers=False,
                               patch_artist=True, manage_ticks=False,
                               medianprops={'color': '#17202A'},
                               whiskerprops={'linewidth': .8, 'color': 'black'},
                               capprops={'linewidth': .8, 'color': 'black'},
                               boxprops={'linewidth': .8, 'edgecolor': 'black'})
            for box in boxes['boxes']:
                box.set_facecolor(color)
        ax.set(xlim=(-.48, 3.48), ylim=(0, ymax), ylabel='Nearest distance (aa)',
               yticks=np.arange(0, 21, 2.5))
        ax.set_xticks(centers, SHORT)
        handles = [Patch(facecolor=DATASET_COLORS[dataset], edgecolor='black',
                         label=dataset) for dataset in DATASETS]
        ax.legend(handles=handles, ncol=2, frameon=False, loc='lower center',
                  bbox_to_anchor=(.5, 1.02))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for text in fig.findobj(matplotlib.text.Text):
            if text.get_visible() and text.get_text():
                bounds = text.get_window_extent(renderer)
                assert fig.bbox.contains(*bounds.p0) and fig.bbox.contains(*bounds.p1), text.get_text()
        for suffix in ('.png', '.pdf', '.svg'):
            fig.savefig(OUTPUT.with_suffix(suffix), dpi=450, facecolor='white')
        plt.close(fig)
    print(OUTPUT.with_suffix('.png'))


if __name__ == '__main__':
    main()
