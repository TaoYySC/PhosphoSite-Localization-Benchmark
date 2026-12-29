#!/usr/bin/env python3
"""Export B0 payload query spectra to a flat NPZ readable across numpy versions."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

if len(sys.argv) < 3:
    raise SystemExit("usage: export_psm_queries.py <payload.pkl> <out.npz>")

payload_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
payload = pickle.load(payload_path.open("rb"))
psm_ids = sorted(payload.keys())
offsets = [0]
mz_values = []
intensity_values = []
for pid in psm_ids:
    query = np.asarray(payload[pid]["query"], dtype=np.float64)
    mz_values.extend(query[:, 0].tolist())
    intensity_values.extend(query[:, 1].tolist())
    offsets.append(len(mz_values))
out_path.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out_path,
    psm_ids=np.array(psm_ids, dtype="U200"),
    offsets=np.asarray(offsets, dtype=np.int64),
    mz=np.asarray(mz_values, dtype=np.float64),
    intensity=np.asarray(intensity_values, dtype=np.float64),
)
print("WROTE", out_path, "n=", len(psm_ids), flush=True)
