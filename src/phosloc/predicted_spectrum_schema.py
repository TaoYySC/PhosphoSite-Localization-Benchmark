"""Unified predicted-spectrum schema aligned with DeepMS2 ions.json and pDeep3 BEGIN IONS.

DeepMS2-phospho native form
---------------------------
JSON list of records::

    {
      "peptide": "SSSMSVTGGR",
      "modification": "S1(Phospho)",
      "charge": 2,
      "ions": {"b1": [...L-1...], "y1": [...], "bn1": [...], ...}
    }

Ion vectors are indexed by ion_number-1 for both b and y (DeepDIA convention).
Channel names match DeepFLR ``ION_SCHEMA`` prefixes (b1/bn1/bo1/bp1/.../y2p2).

pDeep3 native form
------------------
Text blocks::

    BEGIN IONS
    TITLE=PEPTIDE|5,Phospho[S]|2
    pepinfo=PEPTIDE|5,Phospho[S]|2
    b+1=...
    y+1-ModLoss=...
    END IONS

Vectors are also ion_number order (y1..yL-1).

DeepFLR native matrix
---------------------
Shape ``(L-1, 36)`` with columns in ``ION_SCHEMA`` order. Row layout follows
DeepFLR: b ion_number ``n`` at row ``n-1``; y ion_number ``n`` at row
``L-n-1`` (i.e. y vectors are reversed relative to DeepMS2/pDeep3 dumps).

Unified long-form columns (Parquet)
-----------------------------------
``dataset, psm_id, spectrum_id, candidate_id, candidate_sites, peptide,
modification, precursor_charge, predictor, channel, ion_type, ion_number,
fragment_charge, neutral_loss, theoretical_mz, predicted_intensity,
is_theoretically_valid``.
"""
from __future__ import annotations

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

import re
from typing import Any

from adapters.deepflr.common import (
    ION_SCHEMA,
    LOSS_MASS,
    MODIFICATION_MASS,
    PROTON_MASS,
    RESIDUE_MASS,
    WATER_MASS,
)

CHANNEL_RE = re.compile(
    r"^(?P<series>[by])(?P<code>n|o|p|np|op|2p|n2p|o2p|)(?P<charge>[12])$"
)

LOSS_CODE_TO_LABEL = {
    "": None,
    "n": "NH3",
    "o": "H2O",
    "p": "H3PO4",
    "np": "NH3+H3PO4",
    "op": "H2O+H3PO4",
    "2p": "2xH3PO4",
    "n2p": "NH3+2xH3PO4",
    "o2p": "H2O+2xH3PO4",
}

# pDeep3-style line names for the full 36-channel DeepFLR schema.
PDEEP3_CHANNEL_LINES = {
    "b1": "b+1",
    "b2": "b+2",
    "y1": "y+1",
    "y2": "y+2",
    "bn1": "b+1-NH3",
    "bn2": "b+2-NH3",
    "yn1": "y+1-NH3",
    "yn2": "y+2-NH3",
    "bo1": "b+1-H2O",
    "bo2": "b+2-H2O",
    "yo1": "y+1-H2O",
    "yo2": "y+2-H2O",
    "bp1": "b+1-ModLoss",
    "bp2": "b+2-ModLoss",
    "yp1": "y+1-ModLoss",
    "yp2": "y+2-ModLoss",
    "bnp1": "b+1-NH3-ModLoss",
    "bnp2": "b+2-NH3-ModLoss",
    "ynp1": "y+1-NH3-ModLoss",
    "ynp2": "y+2-NH3-ModLoss",
    "bop1": "b+1-H2O-ModLoss",
    "bop2": "b+2-H2O-ModLoss",
    "yop1": "y+1-H2O-ModLoss",
    "yop2": "y+2-H2O-ModLoss",
    "b2p1": "b+1-2ModLoss",
    "b2p2": "b+2-2ModLoss",
    "y2p1": "y+1-2ModLoss",
    "y2p2": "y+2-2ModLoss",
    "bn2p1": "b+1-NH3-2ModLoss",
    "bn2p2": "b+2-NH3-2ModLoss",
    "yn2p1": "y+1-NH3-2ModLoss",
    "yn2p2": "y+2-NH3-2ModLoss",
    "bo2p1": "b+1-H2O-2ModLoss",
    "bo2p2": "b+2-H2O-2ModLoss",
    "yo2p1": "y+1-H2O-2ModLoss",
    "yo2p2": "y+2-H2O-2ModLoss",
}

LONG_FORM_COLUMNS = [
    "dataset",
    "psm_id",
    "spectrum_id",
    "candidate_id",
    "candidate_sites",
    "peptide",
    "modification",
    "precursor_charge",
    "predictor",
    "channel",
    "ion_type",
    "ion_number",
    "fragment_charge",
    "neutral_loss",
    "theoretical_mz",
    "predicted_intensity",
    "is_theoretically_valid",
]


def parse_channel(channel: str) -> dict[str, Any]:
    match = CHANNEL_RE.match(channel)
    if not match:
        raise ValueError(f"unsupported channel: {channel}")
    code = match.group("code")
    return {
        "channel": channel,
        "ion_type": match.group("series"),
        "fragment_charge": int(match.group("charge")),
        "neutral_loss": LOSS_CODE_TO_LABEL[code],
        "loss_code": code,
    }


def schema_document() -> dict[str, Any]:
    channels = []
    for name in ION_SCHEMA:
        meta = parse_channel(name)
        channels.append(
            {
                **meta,
                "deepms2_key": name,
                "pdeep3_line": PDEEP3_CHANNEL_LINES[name],
            }
        )
    return {
        "predictor": "deepflr",
        "ion_schema": list(ION_SCHEMA),
        "n_channels": len(ION_SCHEMA),
        "matrix_layout": {
            "shape": "(L-1, 36)",
            "column_order": "ION_SCHEMA",
            "b_row": "ion_number - 1",
            "y_row": "peptide_length - ion_number - 1",
        },
        "deepms2_ions_json": {
            "record_keys": ["peptide", "modification", "charge", "ions"],
            "ion_vector_index": "ion_number - 1 for b and y",
            "extra_join_keys": [
                "dataset",
                "psm_id",
                "spectrum_id",
                "candidate_id",
                "candidate_sites",
            ],
        },
        "pdeep3_begin_ions": {
            "title_format": "peptide|pos,Phospho[AA];pos,Oxidation[M]|charge",
            "channel_lines": PDEEP3_CHANNEL_LINES,
            "ion_vector_index": "ion_number - 1 for b and y",
        },
        "long_form_columns": LONG_FORM_COLUMNS,
        "channels": channels,
    }


def deepflr_matrix_to_ion_number_vectors(matrix) -> dict[str, list[float]]:
    """Convert DeepFLR (L-1, 36) matrix to DeepMS2/pDeep3 ion-number-ordered vectors."""
    import numpy as np

    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != len(ION_SCHEMA):
        raise ValueError(f"expected (L-1, 36), got {array.shape}")
    ions: dict[str, list[float]] = {}
    for col, channel in enumerate(ION_SCHEMA):
        series = channel[0]
        column = array[:, col]
        if series == "y":
            column = column[::-1]
        ions[channel] = [float(max(0.0, value)) for value in column.tolist()]
    return ions


def decoration_to_deepms2_modification(sequence: str, decoration: list[int]) -> str:
    parts = []
    for index, value in enumerate(decoration):
        aa = sequence[index]
        pos = index + 1
        if value == 1:
            parts.append(f"{aa}{pos}(Phospho)")
        elif value == 2:
            parts.append(f"{aa}{pos}(Oxidation)")
        elif value == 3:
            parts.append(f"{aa}{pos}(Carbamidomethyl)")
    return ";".join(parts)


def decoration_to_pdeep3_modinfo(sequence: str, decoration: list[int]) -> str:
    parts = []
    for index, value in enumerate(decoration):
        aa = sequence[index]
        pos = index + 1
        if value == 1:
            parts.append(f"{pos},Phospho[{aa}]")
        elif value == 2:
            parts.append(f"{pos},Oxidation[{aa}]")
    return ";".join(parts)


def fragment_is_theoretically_valid(
    sequence: str,
    decoration: list[int],
    ion_type: str,
    ion_number: int,
    neutral_loss: str | None,
) -> bool:
    """Heuristic validity for NL channels (phospho / H2O / NH3 composition)."""
    if ion_number < 1 or ion_number >= len(sequence):
        return False
    indexes = range(ion_number) if ion_type == "b" else range(len(sequence) - ion_number, len(sequence))
    residues = [sequence[i] for i in indexes]
    mods = [int(decoration[i]) for i in indexes]
    n_phospho = sum(1 for m in mods if m == 1)
    if neutral_loss is None:
        return True
    if "2xH3PO4" in neutral_loss:
        return n_phospho >= 2
    if "H3PO4" in neutral_loss:
        return n_phospho >= 1
    if "H2O" in neutral_loss and not any(aa in "STED" for aa in residues):
        return False
    if "NH3" in neutral_loss and not any(aa in "RKNQ" for aa in residues):
        return False
    return True


def theoretical_mz_for_channel(
    sequence: str,
    decoration: list[int],
    channel: str,
    ion_number: int,
) -> float:
    meta = parse_channel(channel)
    loss = meta["neutral_loss"]
    series = meta["ion_type"]
    charge = meta["fragment_charge"]
    indexes = range(ion_number) if series == "b" else range(len(sequence) - ion_number, len(sequence))
    mass = sum(RESIDUE_MASS[sequence[i]] for i in indexes)
    mass += sum(MODIFICATION_MASS[int(decoration[i])] for i in indexes)
    if series == "y":
        mass += WATER_MASS
    mass += charge * PROTON_MASS
    if loss:
        if "2xH3PO4" in loss:
            mass -= 2 * LOSS_MASS["H3PO4"]
        elif "H3PO4" in loss:
            mass -= LOSS_MASS["H3PO4"]
        if "NH3" in loss:
            mass -= LOSS_MASS["NH3"]
        if "H2O" in loss:
            mass -= LOSS_MASS["H2O"]
    return mass / charge
