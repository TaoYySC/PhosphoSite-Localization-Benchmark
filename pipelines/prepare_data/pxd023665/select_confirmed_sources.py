"""Bind user-confirmed local sources to hashes without rewriting historical QC."""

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

from concurrent.futures import ThreadPoolExecutor
from pipelines.prepare_data.pxd023665.preprocess import DATA, OUTPUT, read_tsv, save_json
from pipelines.prepare_data.pxd023665.reconcile_raws import ARCHIVE, digests
from pathlib import Path


def select(row):
    original = Path(row['raw_path'])
    hashes = digests(original)
    if original.stat().st_size != int(row['expected_bytes']):
        raise ValueError(f"wrong RAW size: {original}")
    record = {'run_id': row['run_id'], 'original_path': str(original),
              'original_hashes': hashes, 'expected_md5': row['expected_md5'],
              'pride_checksum_untyped': row['pride_checksum_untyped'],
              'selected_path': str(original), 'status': 'user_confirmed_source'}
    if hashes['md5'] != row['md5'] or hashes['sha1'] != row['sha1']:
        raise ValueError(f"original changed since inventory: {original}")
    if row['integrity_pass'].lower() == 'true':
        record['status'] = 'local_matches_both_references'
    else:
        for folder in ('repaired', 'aspera_test'):
            source = DATA / folder / row['raw_file']
            if not source.is_file() or source.stat().st_size != int(row['expected_bytes']):
                continue
            source_hashes = digests(source)
            if (source_hashes['md5'] == row['expected_md5']
                    and source_hashes['sha1'] == row['pride_checksum_untyped']):
                record.update(status='independent_source_matches_both_references',
                              selected_path=str(source), source_copy_path=str(source),
                              source_url=f"{ARCHIVE}/{row['raw_file']}", source_hashes=source_hashes)
                break
    print(row['run_id'], record['status'], flush=True)
    return record


if __name__ == '__main__':
    rows = list(read_tsv(OUTPUT / 'reference/run_metadata.tsv'))
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(select, rows))
    save_json(OUTPUT / 'qc/raw_reconciliation.json', {
        'dataset': 'PXD023665', 'runs': records, 'unresolved_runs': [],
        'source_confirmation': 'User confirmed RAW provenance and requested conversion',
        'original_raws_preserved': True,
        'note': 'User provenance confirmation does not change historical checksum results.',
    })
