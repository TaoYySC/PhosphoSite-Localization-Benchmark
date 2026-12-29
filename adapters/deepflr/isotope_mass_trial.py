"""Mass-only isotope adapter for an explicitly unvalidated intensity-transfer trial."""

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

import numpy as np
from adapters.deepflr.common import ION_SCHEMA, fixed_chemistry_decoration
from pipelines.prepare_data.benchmark_inputs.build_candidate_ions import deepflr_theoretical

ISOTOPES = {
    'Label:13C(6)15N(2)': ('K', 8.014199),
    'Label:13C(6)15N(4)': ('R', 10.008269),
}


def trial_coordinates(sequence, phospho_sites, modifications):
    """Keep isotope chemistry in coordinates; expose the light model input separately.

    Relative intensity transfer and isotope-bearing neutral loss are NOT validated.
    No new native modification feature IDs or trained isotope semantics are implied.
    """
    fixed = []; isotope_mass = np.zeros(len(sequence), dtype=np.float64)
    occupied = set()
    for m in modifications:
        if m['name'] not in ISOTOPES:
            fixed.append(m); continue
        residue, delta = ISOTOPES[m['name']]; pos = int(m['position'])
        if not 1 <= pos <= len(sequence) or sequence[pos - 1] != residue or pos in occupied:
            raise ValueError('Invalid or duplicated isotope position')
        if 'mass_delta' in m and abs(float(m['mass_delta']) - delta) > 1e-6:
            raise ValueError('Source isotope delta disagrees with isotope definition')
        occupied.add(pos); isotope_mass[pos - 1] = delta
    decoration = np.array(fixed_chemistry_decoration(sequence, phospho_sites, fixed), dtype=np.int8)
    light = deepflr_theoretical(sequence, decoration)
    heavy = light.copy(); prefix = np.cumsum(isotope_mass)
    for column, channel in enumerate(ION_SCHEMA):
        mass = prefix[:-1] if channel[0] == 'b' else prefix[-1] - prefix[:-1]
        heavy[:, column] += mass / int(channel[-1])
    return decoration, light, heavy
