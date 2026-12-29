"""Load native predicted spectra for held-out PSMs."""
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

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phosloc.prediction_config import (
    BASE_PYTHON,
    LEGACY,
    DEEPFLR_CACHE,
    DEEPMS2_RAW_CHANNELS,
    DEEPMS2_ROOT,
    HELD_OUT,
    OUT,
    PAYLOAD,
    PDEEP3_CHANNELS,
    PDEEP3_LINES,
    PDEEP3_REL,
    ROOT,
)

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.deepflr.benchmark import candidate_decoration  # noqa: E402
from adapters.deepflr.common import ION_SCHEMA  # noqa: E402
from phosloc.predicted_spectrum_schema import (  # noqa: E402
    decoration_to_deepms2_modification,
    decoration_to_pdeep3_modinfo,
    deepflr_matrix_to_ion_number_vectors,
    fragment_is_theoretically_valid,
    parse_channel,
    theoretical_mz_for_channel,
)


def iter_native_fragments(
    sequence: str,
    candidate_id: str,
    decoration: list[int],
    ions: dict[str, list[float]],
    channels: list[str],
    layer: str,
    include_zeros: bool = True,
):
    length = len(sequence)
    for channel in channels:
        if channel not in ions:
            continue
        meta = parse_channel(channel)
        vector = ions[channel]
        for ion_number in range(1, length):
            if not fragment_is_theoretically_valid(
                sequence,
                decoration,
                meta["ion_type"],
                ion_number,
                meta["neutral_loss"],
            ):
                continue
            idx = ion_number - 1
            if idx >= len(vector):
                raise ValueError(f"Truncated native vector: {channel} {len(vector)} < {length - 1}")
            intensity = float(vector[idx])
            if not np.isfinite(intensity) or intensity < 0:
                raise ValueError(f"Invalid native intensity: {channel} {intensity}")
            if intensity <= 0.0 and not include_zeros:
                continue
            mz = theoretical_mz_for_channel(sequence, decoration, channel, ion_number)
            yield dict(
                candidate_id=candidate_id,
                ion_series=meta["ion_type"],
                fragment_ordinal=ion_number,
                fragment_charge=meta["fragment_charge"],
                neutral_loss=meta["neutral_loss"],
                theoretical_mz=mz,
                predicted_intensity=max(0.0, intensity),
                channel=channel,
                layer=layer,
            )


def ensure_query_cache() -> dict[str, np.ndarray]:
    cache_path = LEGACY / "cache" / "psm_queries.npz"
    if not cache_path.exists():
        export = Path(__file__).resolve().parent / "export_psm_queries.py"
        subprocess.run(
            [str(BASE_PYTHON), str(export), str(PAYLOAD), str(cache_path)],
            check=True,
        )
    archive = np.load(cache_path, allow_pickle=True)
    if "queries" in archive.files:
        return {str(pid): np.asarray(q) for pid, q in zip(archive["psm_ids"], archive["queries"])}
    out = {}
    offsets = archive["offsets"]
    mz = archive["mz"]
    intensity = archive["intensity"]
    for pid, start, end in zip(archive["psm_ids"], offsets[:-1], offsets[1:]):
        out[str(pid)] = np.column_stack([mz[start:end], intensity[start:end]])
    return out


def oxidation_sites(row):
    mods = json.loads(str(getattr(row, "other_modifications", "[]")))
    if any(m.get("name") != "Oxidation" for m in mods):
        raise ValueError("Unsupported fixed chemistry")
    return ";".join(str(m["position"]) for m in mods)


class DeepFLRLoader:
    def __init__(self, dataset: str):
        base = DEEPFLR_CACHE / dataset
        manifest = pd.read_csv(base / "candidate_manifest.tsv", sep="\t", low_memory=False).reset_index(
            drop=True
        )
        archive = np.load(base / "candidate_spectra.npz", allow_pickle=True)
        self.manifest = manifest
        self.predictions = archive["prediction"]
        self.by_psm = {
            pid: group.sort_values("candidate_rank")
            for pid, group in manifest.groupby("psm_id", sort=False)
        }

    def fragments_for_psm(self, pid: str, sites: list[str], include_zeros: bool = True) -> list[dict] | None:
        group = self.by_psm.get(pid)
        if group is None:
            return None
        if set(group.candidate_sites.astype(str)) != set(sites):
            return None
        rows = []
        for row in group.itertuples():
            matrix = np.asarray(self.predictions[int(row.Index)], dtype=np.float32)
            sequence = str(row.sequence)
            decoration = candidate_decoration(sequence, str(row.candidate_sites), str(row.oxidation_sites))
            matrix = np.expm1(np.log(2.0) * matrix)  # invert benchmark log2(1+relative intensity)
            ions = deepflr_matrix_to_ion_number_vectors(matrix)
            rows.extend(
                iter_native_fragments(
                    sequence, str(row.candidate_sites), decoration, ions, ION_SCHEMA, "raw_model", include_zeros
                )
            )
        return rows


class DeepMS2Loader:
    def __init__(self, dataset: str):
        work = DEEPMS2_ROOT / dataset / "full"
        self.index: dict[tuple[str, str, int], dict] = {}
        for path in sorted((work / "msp").glob("*.prediction.ions.json")):
            charge = int(path.name.split("charge")[1].split(".")[0])
            for record in json.loads(path.read_text(encoding="utf-8")):
                key = (str(record["peptide"]), str(record.get("modification") or ""), charge)
                self.index[key] = record

    def fragments_for_psm(self, row, sites: list[str], include_zeros: bool = True) -> list[dict] | None:
        sequence = str(row.peptide_sequence)
        charge = int(row.precursor_charge)
        rows = []
        for site in sites:
            decoration = candidate_decoration(sequence, site, oxidation_sites(row))
            modification = decoration_to_deepms2_modification(sequence, decoration)
            record = self.index.get((sequence, modification, charge))
            if record is None:
                return None
            rows.extend(
                iter_native_fragments(
                    sequence, site, decoration, record["ions"], DEEPMS2_RAW_CHANNELS, "raw_model", include_zeros
                )
            )
        return rows


class PDeep3Loader:
    def __init__(self, dataset: str):
        self.cache_path = OUT / "cache" / f"pdeep3_ion_index_{dataset}.npz"
        self.index: dict[str, dict[str, list[float]]] = {}
        if self.cache_path.exists():
            archive = np.load(self.cache_path, allow_pickle=True)
            for key, channels in zip(archive["keys"], archive["channels"]):
                # NPZ may store 0-d object arrays (need .item()) or already-unwrapped dicts.
                if isinstance(channels, dict):
                    self.index[str(key)] = channels
                elif hasattr(channels, "item"):
                    self.index[str(key)] = channels.item()
                else:
                    self.index[str(key)] = channels
        else:
            self._build(dataset)

    def _build(self, dataset: str):
        wanted: set[str] = set()
        held = pd.read_parquet(
            HELD_OUT, columns=["dataset", "peptide_sequence", "precursor_charge", "candidate_sites", "other_modifications"]
        )
        held = held.loc[held.dataset.eq(dataset)]
        for record in held.to_dict("records"):
            sequence = str(record["peptide_sequence"])
            charge = int(record["precursor_charge"])
            for site in str(record["candidate_sites"]).split(";"):
                if not site:
                    continue
                decoration = candidate_decoration(sequence, site, ";".join(str(m["position"]) for m in json.loads(record["other_modifications"])))
                modinfo = decoration_to_pdeep3_modinfo(sequence, decoration)
                wanted.add(f"{sequence}|{modinfo}|{charge}")

        path = ROOT / PDEEP3_REL.format(dataset=dataset)
        current_title = None
        channels: dict[str, list[float]] = {}
        with path.open("r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if line == "BEGIN IONS":
                    channels = {}
                    current_title = None
                    continue
                if line == "END IONS":
                    if current_title and current_title in wanted:
                        self.index[current_title] = dict(channels)
                    continue
                if line.startswith("TITLE="):
                    current_title = line.split("=", 1)[1]
                    continue
                if "=" not in line:
                    continue
                name, values = line.split("=", 1)
                if name not in PDEEP3_LINES:
                    continue
                channel = PDEEP3_LINES[name]
                parsed = []
                for token in values.split(","):
                    token = token.strip()
                    if not token or token in {"-0.0"}:
                        parsed.append(0.0)
                    else:
                        parsed.append(max(0.0, float(token)))
                channels[channel] = parsed[::-1] if channel.startswith("y") else parsed
        keys = np.array(list(self.index.keys()), dtype=object)
        vals = np.array([self.index[k] for k in keys], dtype=object)
        np.savez_compressed(self.cache_path, keys=keys, channels=vals)
        print("BUILT pDeep3 index", dataset, len(self.index), flush=True)

    def fragments_for_psm(self, row, sites: list[str], include_zeros: bool = True) -> list[dict] | None:
        sequence = str(row.peptide_sequence)
        charge = int(row.precursor_charge)
        rows = []
        for site in sites:
            decoration = candidate_decoration(sequence, site, oxidation_sites(row))
            modinfo = decoration_to_pdeep3_modinfo(sequence, decoration)
            key = f"{sequence}|{modinfo}|{charge}"
            channels = self.index.get(key)
            if channels is None:
                return None
            rows.extend(
                iter_native_fragments(
                    sequence, site, decoration, channels, PDEEP3_CHANNELS, "raw_model", include_zeros
                )
            )
        return rows


def get_loader(predictor: str, dataset: str):
    if predictor == "DeepFLR":
        return DeepFLRLoader(dataset)
    if predictor == "DeepMS2":
        return DeepMS2Loader(dataset)
    return PDeep3Loader(dataset)