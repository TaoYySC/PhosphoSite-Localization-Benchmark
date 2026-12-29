"""Disk-backed, read-only logical index of the large Stage 3 fragment reference."""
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

import csv
import gzip
import hashlib
import sqlite3
from functools import lru_cache
from pathlib import Path

from phosloc.models import Ion


SCHEMA_VERSION = "stage4-reference-v1"


class Stage3Reference:
    def __init__(self, stage3: Path, cache_path: Path, required_keys: set[str]):
        self.stage3 = stage3
        self.cache_path = cache_path
        self.required_keys = required_keys
        self.selection_hash = hashlib.sha256("\n".join(sorted(required_keys)).encode()).hexdigest()
        self.connection = sqlite3.connect(cache_path)
        self.connection.execute("PRAGMA query_only=OFF")
        self._ensure_index()

    def close(self) -> None:
        self.connection.close()

    def _ensure_index(self) -> None:
        version = self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='metadata'"
        ).fetchone()
        if version:
            stored = self.connection.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
            selection = self.connection.execute("SELECT value FROM metadata WHERE key='selection_hash'").fetchone()
            complete = self.connection.execute("SELECT value FROM metadata WHERE key='complete'").fetchone()
            if stored and stored[0] == SCHEMA_VERSION and selection and selection[0] == self.selection_hash and complete and complete[0] == "1":
                return
            raise ValueError(f"incompatible Stage 4 cache: {self.cache_path}")
        self.connection.executescript("""
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE isomers (peptide_key TEXT, isomer_id TEXT, positions TEXT,
                                  PRIMARY KEY(peptide_key, isomer_id));
            CREATE TABLE pairs (peptide_key TEXT, pair_id TEXT, isomer_a TEXT, isomer_b TEXT,
                                PRIMARY KEY(peptide_key, pair_id));
            CREATE TABLE ions (peptide_key TEXT, pair_id TEXT, isomer_id TEXT, positions TEXT,
                               cleavage INTEGER, series TEXT, charge INTEGER, number INTEGER,
                               theoretical_mz REAL);
        """)
        self.connection.execute("INSERT INTO metadata VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
        self.connection.execute("INSERT INTO metadata VALUES ('selection_hash', ?)", (self.selection_hash,))
        with gzip.open(self.stage3 / "theoretical_isomers.tsv.gz", "rt", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            self.connection.executemany(
                "INSERT INTO isomers VALUES (?,?,?)",
                ((row["theoretical_peptide_key"], row["positional_isomer_id"], row["phosphate_positions"])
                 for row in reader if row["theoretical_peptide_key"] in self.required_keys),
            )
        with gzip.open(self.stage3 / "theoretical_sdi_pairs.tsv.gz", "rt", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            self.connection.executemany(
                "INSERT INTO pairs VALUES (?,?,?,?)",
                ((row["theoretical_peptide_key"], row["isomer_pair_id"], row["isomer_a"], row["isomer_b"])
                 for row in reader if row["theoretical_peptide_key"] in self.required_keys),
            )
        batch = []
        with gzip.open(self.stage3 / "theoretical_site_determining_ions.tsv.gz", "rt", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row["theoretical_peptide_key"] not in self.required_keys:
                    continue
                batch.append((row["theoretical_peptide_key"], row["isomer_pair_id"], row["positional_isomer_id"],
                              row["phosphate_positions"], int(row["cleavage_position"]), row["ion_series"],
                              int(row["ion_charge"]), int(row["ion_number"]), float(row["theoretical_mz"])))
                if len(batch) >= 100000:
                    self.connection.executemany("INSERT INTO ions VALUES (?,?,?,?,?,?,?,?,?)", batch)
                    self.connection.commit()
                    batch.clear()
        if batch:
            self.connection.executemany("INSERT INTO ions VALUES (?,?,?,?,?,?,?,?,?)", batch)
        self.connection.executescript("CREATE INDEX ions_key_idx ON ions(peptide_key); CREATE INDEX pairs_key_idx ON pairs(peptide_key);")
        self.connection.execute("INSERT INTO metadata VALUES ('complete', '1')")
        self.connection.commit()

    @lru_cache(maxsize=256)
    def isomers(self, key: str) -> dict[str, str]:
        return dict(self.connection.execute("SELECT isomer_id, positions FROM isomers WHERE peptide_key=? ORDER BY isomer_id", (key,)))

    @lru_cache(maxsize=256)
    def pairs(self, key: str) -> dict[str, tuple[str, str]]:
        return {row[0]: (row[1], row[2]) for row in self.connection.execute(
            "SELECT pair_id,isomer_a,isomer_b FROM pairs WHERE peptide_key=? ORDER BY pair_id", (key,)
        )}

    @lru_cache(maxsize=256)
    def ions(self, key: str) -> list[Ion]:
        return [Ion(*row) for row in self.connection.execute(
            "SELECT pair_id,isomer_id,positions,cleavage,series,charge,number,theoretical_mz "
            "FROM ions WHERE peptide_key=? ORDER BY pair_id,isomer_id,cleavage,series,charge", (key,)
        )]
