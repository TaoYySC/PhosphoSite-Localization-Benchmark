"""Compare diagnostic cleavage density within each disagreement class."""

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
          / 'two_dataset_v1/plot_data/psm_geometry.parquet')
OUTPUT = ROOT / 'Figure2_Individual_Plots/mean_cleavage_density_combined'
CLASSES = ('Full consensus', 'Dominant consensus', 'Partial disagreement', 'Strong disagreement')


def plot_metric(metric, ylabel, output, *, source=SOURCE, show_counts=False):
    frame = pd.read_parquet(source, columns=['dataset', 'disagreement_class', metric])
    groups = frame.groupby(['dataset', 'disagreement_class'])[metric]
    positions = np.arange(len(CLASSES))
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(135 / 25.4, 86 / 25.4))
        fig.subplots_adjust(left=.126, right=.975, bottom=.15, top=.85)
        for index, (dataset, color) in enumerate(DATASET_COLORS.items()):
            values = [groups.get_group((dataset, level)).dropna().to_numpy() for level in CLASSES]
            spacing = .36 if show_counts else .29
            dataset_positions = positions + (index - .5) * spacing
            boxes = ax.boxplot(values, positions=dataset_positions,
                               widths=.28 if show_counts else .24, whis=1.5, showfliers=False, patch_artist=True,
                               manage_ticks=False, medianprops={'color': '#17202A'})
            for box in boxes['boxes']:
                box.set_facecolor(color)
        ax.set(xlim=(-.48, 3.48), ylim=(0, 1.03 if show_counts else 1), ylabel=ylabel,
               yticks=np.linspace(0, 1, 6 if show_counts else 5))
        ax.set_xticks(positions, [level.split()[0] for level in CLASSES])
        handles = [Patch(facecolor=color, edgecolor='black', label=dataset)
                   for dataset, color in DATASET_COLORS.items()]
        ax.legend(handles=handles, ncol=2, frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.02))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for text in fig.findobj(matplotlib.text.Text):
            if text.get_visible() and text.get_text():
                bounds = text.get_window_extent(renderer)
                assert 0 <= bounds.x0 <= bounds.x1 <= fig.bbox.width, text.get_text()
                assert 0 <= bounds.y0 <= bounds.y1 <= fig.bbox.height, text.get_text()
        for extension in ('.png', '.pdf', '.svg'):
            fig.savefig(output.with_suffix(extension), dpi=450, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    plot_metric('mean_cleavage_density', 'Diagnostic cleavage density', OUTPUT)
