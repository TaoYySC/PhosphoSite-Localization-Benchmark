import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np


ION_SCHEMA = (
    "b1,bn1,bo1,b2,bn2,bo2,"
    "y1,yn1,yo1,y2,yn2,yo2,"
    "bp1,bnp1,bop1,bp2,bnp2,bop2,"
    "yp1,ynp1,yop1,yp2,ynp2,yop2,"
    "b2p1,bn2p1,bo2p1,b2p2,bn2p2,bo2p2,"
    "y2p1,yn2p1,yo2p1,y2p2,yn2p2,yo2p2"
).split(",")

RESIDUE_MASS = {
    "A": 71.037114, "R": 156.101111, "N": 114.042927, "D": 115.026943,
    "C": 103.009185, "E": 129.042593, "Q": 128.058578, "G": 57.021464,
    "H": 137.058912, "I": 113.084064, "L": 113.084064, "K": 128.094963,
    "M": 131.040485, "F": 147.068414, "P": 97.052764, "S": 87.032028,
    "T": 101.047679, "W": 186.079313, "Y": 163.06332, "V": 99.068414,
}
MODIFICATION_MASS = {0: 0.0, 1: 79.966331, 2: 15.994915, 3: 57.021464, 4: 42.010565}


def fixed_chemistry_decoration(sequence, phospho_sites, modifications):
    """Use documented native feature IDs; reject unsupported isotope chemistry."""
    definitions = {"Oxidation": ("M", 2), "Carbamidomethyl": ("C", 3)}
    result = [0] * len(sequence)
    for modification in modifications:
        name = modification["name"]
        if name not in definitions:
            raise ValueError("no native modification feature contract: " + name)
        residue, code = definitions[name]
        position = int(modification["position"])
        if not 1 <= position <= len(sequence) or sequence[position - 1] != residue or result[position - 1]:
            raise ValueError("invalid or duplicated fixed modification position")
        result[position - 1] = code
    for position in phospho_sites:
        if not 1 <= position <= len(sequence) or sequence[position - 1] not in "STY" or result[position - 1]:
            raise ValueError("invalid phosphorylation candidate position")
        result[position - 1] = 1
    return result
LOSS_MASS = {None: 0.0, "H2O": 18.010565, "NH3": 17.026549, "H3PO4": 97.976897}
PROTON_MASS = 1.007276
WATER_MASS = 18.010565

E1_BLOCK_LENGTH = 27
E1_DESIGN_SITE_OFFSET = 12  # zero-based in R + scaffold block


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def read_fasta(path):
    records = {}
    header = None
    chunks = []
    with Path(path).open("r", encoding="ascii") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith(">"):
                if header is not None:
                    records[header] = "".join(chunks)
                header = line[1:]
                chunks = []
            elif line:
                chunks.append(line)
    if header is not None:
        records[header] = "".join(chunks)
    return records


def all_occurrences(sequence, peptide):
    start = 0
    while True:
        index = sequence.find(peptide, start)
        if index < 0:
            return
        yield index
        start = index + 1


def infer_e1_truth(peptide, e1_sequence):
    """Map an E1 peptide to the designed center residue without search localization.

    E1 is a concatenation of 27-aa blocks. Each block is
    R + QDEDYDEQVE + X[STY]X + QDEDDNDVYILTK. The middle residue of
    the three-residue variable window is the synthesized phosphosite.
    """
    local_sites = set()
    occurrences = list(all_occurrences(e1_sequence, peptide))
    for peptide_start in occurrences:
        peptide_end = peptide_start + len(peptide)
        first_block = peptide_start // E1_BLOCK_LENGTH
        last_block = (peptide_end - 1) // E1_BLOCK_LENGTH
        for block_index in range(first_block, last_block + 1):
            site_global = block_index * E1_BLOCK_LENGTH + E1_DESIGN_SITE_OFFSET
            if peptide_start <= site_global < peptide_end:
                local_sites.add(site_global - peptide_start + 1)
    status = "unique" if len(local_sites) == 1 else "ambiguous"
    reason = "" if local_sites else "peptide_does_not_cover_e1_design_site"
    if len(local_sites) > 1:
        reason = "fasta_occurrences_imply_multiple_local_design_sites"
    return {
        "sites": sorted(local_sites),
        "status": status,
        "reason": reason,
        "occurrence_count": len(occurrences),
    }


def spectrum_id(dataset, raw_file, native_scan):
    return "{}:{}:scan={}".format(dataset, Path(str(raw_file)).stem, int(native_scan))


def sty_sites(sequence):
    return [index for index, residue in enumerate(sequence, start=1) if residue in "STY"]


def enumerate_site_combinations(sequence, n_phospho):
    sites = sty_sites(sequence)
    if n_phospho < 1 or n_phospho > len(sites):
        return []
    return [tuple(items) for items in itertools.combinations(sites, n_phospho)]


def parse_modified_sequence(modified_sequence, sequence):
    """Parse only modifications explicitly present in the source sequence.

    Some DeepFLR demo utilities assume fixed carbamidomethyl C. PXD000138's
    search configuration does not, so untagged cysteine remains unmodified.
    """
    text = str(modified_sequence).strip("_")
    decoration = [0 for _ in sequence]
    phospho_sites = []
    residue_index = 0
    cursor = 0
    while cursor < len(text):
        char = text[cursor]
        if char.isalpha() and char.isupper():
            if residue_index >= len(sequence) or sequence[residue_index] != char:
                raise ValueError("modified sequence disagrees with stripped sequence")
            residue_index += 1
            cursor += 1
            continue
        if char == "(":
            end = text.index(")", cursor)
            tag = text[cursor + 1 : end].lower()
            if residue_index == 0:
                if tag in {"ac", "acetyl (protein n-term)"}:
                    decoration[0] = 4
                else:
                    raise ValueError("unsupported N-terminal modification: {}".format(tag))
            elif tag in {"ph", "phospho (sty)"}:
                decoration[residue_index - 1] = 1
                phospho_sites.append(residue_index)
            elif tag in {"ox", "oxidation (m)"}:
                decoration[residue_index - 1] = 2
            elif tag in {"cam", "carbamidomethyl (c)"}:
                decoration[residue_index - 1] = 3
            else:
                raise ValueError("unsupported modification: {}".format(tag))
            cursor = end + 1
            continue
        raise ValueError("cannot parse modified sequence at {!r}".format(text[cursor:]))
    if residue_index != len(sequence):
        raise ValueError("modified sequence length disagrees with stripped sequence")
    return decoration, phospho_sites


def decoration_for_candidate(sequence, base_decoration, sites):
    result = [0 if value == 1 else int(value) for value in base_decoration]
    for site in sites:
        if site < 1 or site > len(sequence) or sequence[site - 1] not in "STY":
            raise ValueError("invalid phosphosite {} for {}".format(site, sequence))
        result[site - 1] = 1
    return result


def modified_sequence_from_decoration(sequence, decoration):
    tags = {1: "(Phospho (STY))", 2: "(Oxidation (M))", 3: "(Carbamidomethyl (C))"}
    parts = []
    if decoration and decoration[0] == 4:
        parts.append("(Acetyl (Protein N-term))")
    for residue, value in zip(sequence, decoration):
        parts.append(residue)
        if value in tags:
            parts.append(tags[value])
    return "_" + "".join(parts) + "_"


MATCH_RE = re.compile(
    r"^(?P<series>[by])(?P<number>\d+)"
    r"(?:-(?P<loss>H2O|NH3|H3PO4))?"
    r"(?:\((?P<charge>[12])\+\))?"
    r"(?P<unsupported>\*)?$"
)


def annotation_to_channel(annotation, peptide_length):
    match = MATCH_RE.match(str(annotation))
    if not match or match.group("unsupported"):
        return None
    series = match.group("series")
    number = int(match.group("number"))
    charge = int(match.group("charge") or 1)
    loss_code = {None: "", "NH3": "n", "H2O": "o", "H3PO4": "p"}[
        match.group("loss")
    ]
    channel = "{}{}{}".format(series, loss_code, charge)
    if channel not in ION_SCHEMA:
        return None
    row = number - 1 if series == "b" else peptide_length - number - 1
    if row < 0 or row >= peptide_length - 1:
        return None
    return row, ION_SCHEMA.index(channel), channel


def theoretical_fragment_mz(sequence, decoration, series, number, charge=1, loss=None):
    if series not in {"b", "y"} or charge not in {1, 2}:
        raise ValueError("unsupported fragment definition")
    if number < 1 or number >= len(sequence):
        raise ValueError("fragment number outside peptide")
    indexes = range(number) if series == "b" else range(len(sequence) - number, len(sequence))
    mass = sum(RESIDUE_MASS[sequence[index]] for index in indexes)
    mass += sum(MODIFICATION_MASS[int(decoration[index])] for index in indexes)
    if series == "y":
        mass += WATER_MASS
    mass += charge * PROTON_MASS
    mass -= LOSS_MASS[loss]
    return mass / charge


def precursor_neutral_mass(sequence, decoration):
    return (
        sum(RESIDUE_MASS[residue] for residue in sequence)
        + sum(MODIFICATION_MASS[int(value)] for value in decoration)
        + WATER_MASS
    )


def normalize_ions(ions):
    array = np.asarray(ions, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != len(ION_SCHEMA):
        raise ValueError("ions must have shape (L-1, 36)")
    if not np.isfinite(array).all():
        raise ValueError("ions contain NaN or Inf")
    maximum = float(array.max()) if array.size else 0.0
    if maximum <= 0:
        raise ValueError("ions have zero maximum intensity")
    return np.log2(1.0 + array / maximum).astype(np.float32)


def cosine_score(left, right):
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = math.sqrt(float(np.dot(a, a))) * math.sqrt(float(np.dot(b, b)))
    if denominator == 0:
        return float("nan")
    return float(np.dot(a, b) / denominator)
