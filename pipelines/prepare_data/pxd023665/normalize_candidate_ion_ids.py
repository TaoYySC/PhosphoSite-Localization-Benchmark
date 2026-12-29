#!/usr/bin/env python3
"""Make candidate-ion archives readable by the frozen DeepFLR environment.

Conversion must be run with an environment capable of reading the original
NumPy 2.x object pickle.  Validation is deliberately compatible with the old
NumPy used by DeepFLR and never enables pickle loading.
"""

import argparse
import csv
import hashlib
import os
import stat
import tempfile
from pathlib import Path

import numpy as np


REQUIRED_KEYS = {
    "candidate_id",
    "deepflr_values",
    "deepflr_offsets",
    "prosit_values",
}


def run_ids(package):
    manifest = package / "common" / "run_assets.tsv"
    if not manifest.is_file():
        raise FileNotFoundError("Missing run manifest: {}".format(manifest))
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    values = [row["run_id"] for row in rows]
    if len(values) != 12 or len(set(values)) != 12:
        raise ValueError("Expected exactly 12 unique runs, found {}".format(len(values)))
    return values


def archive_path(package, run_id):
    return package / "native" / "candidate_ions" / run_id / "candidate_ions.npz"


def array_digest(value):
    contiguous = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(repr(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def expected_candidate_ids(package, run_id):
    manifest = package / "common" / "runs" / run_id / "candidate_manifest.tsv"
    with manifest.open(newline="") as handle:
        return [row["candidate_id"] for row in csv.DictReader(handle, delimiter="\t")]


def validate_archive(package, run_id):
    path = archive_path(package, run_id)
    expected = expected_candidate_ids(package, run_id)
    # allow_pickle=False is intentional: this is the exact access mode that
    # must work inside the NumPy 1.18 DeepFLR environment.
    with np.load(str(path), allow_pickle=False) as archive:
        missing = REQUIRED_KEYS.difference(archive.files)
        if missing:
            raise ValueError("{} is missing arrays: {}".format(path, sorted(missing)))
        candidate_ids = archive["candidate_id"]
        if candidate_ids.dtype.kind not in ("U", "S"):
            raise TypeError(
                "{} candidate_id must be Unicode/string, found {}".format(
                    path, candidate_ids.dtype
                )
            )
        actual = [str(value) for value in candidate_ids.tolist()]
        if actual != expected:
            raise ValueError("{} candidate_id order differs from manifest".format(path))
        deep = archive["deepflr_values"]
        offsets = archive["deepflr_offsets"]
        prosit = archive["prosit_values"]
        if offsets.shape != (len(expected) + 1,):
            raise ValueError("{} has invalid DeepFLR offsets".format(path))
        if deep.shape != (int(offsets[-1]), 36):
            raise ValueError("{} has invalid DeepFLR tensor shape".format(path))
        if prosit.shape != (len(expected), 174):
            raise ValueError("{} has invalid Prosit tensor shape".format(path))
    return len(expected)


def convert_archive(package, run_id):
    path = archive_path(package, run_id)
    expected = expected_candidate_ids(package, run_id)
    with np.load(str(path), allow_pickle=True) as archive:
        missing = REQUIRED_KEYS.difference(archive.files)
        if missing:
            raise ValueError("{} is missing arrays: {}".format(path, sorted(missing)))
        arrays = {key: np.array(archive[key], copy=True) for key in archive.files}

    old_ids = [str(value) for value in arrays["candidate_id"].tolist()]
    if old_ids != expected:
        raise ValueError("{} candidate_id order differs from manifest".format(path))
    numeric_keys = ("deepflr_values", "deepflr_offsets", "prosit_values")
    original_digests = {key: array_digest(arrays[key]) for key in numeric_keys}
    arrays["candidate_id"] = np.asarray(old_ids, dtype=str)

    file_mode = stat.S_IMODE(path.stat().st_mode)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}.".format(path.name), suffix=".partial.npz", dir=str(path.parent)
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(str(temporary), **arrays)
        with np.load(str(temporary), allow_pickle=False) as rewritten:
            if rewritten["candidate_id"].dtype.kind not in ("U", "S"):
                raise TypeError("Rewritten candidate_id is still an object array")
            if [str(value) for value in rewritten["candidate_id"].tolist()] != expected:
                raise ValueError("Rewritten candidate IDs changed")
            for key in numeric_keys:
                if array_digest(rewritten[key]) != original_digests[key]:
                    raise ValueError("Rewritten {} array changed".format(key))
        os.chmod(str(temporary), file_mode)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
        directory_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument(
        "--convert",
        action="store_true",
        help="atomically replace object candidate_id arrays with Unicode arrays",
    )
    args = parser.parse_args()
    package = args.package.resolve()
    runs = run_ids(package)
    if args.convert:
        for run_id in runs:
            convert_archive(package, run_id)
            print("converted\t{}".format(run_id))
    total = 0
    for run_id in runs:
        count = validate_archive(package, run_id)
        total += count
        print("validated\t{}\t{}".format(run_id, count))
    print("candidate-ion compatibility passed: {} runs, {} candidates".format(len(runs), total))


if __name__ == "__main__":
    main()
