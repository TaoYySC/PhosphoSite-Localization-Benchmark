"""Concatenate shard outputs: merge_shards.py <directory> [<directory> ...]. Files named ``stem.shardK.ext`` -> ``stem.ext``."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

for directory in map(Path, sys.argv[1:]):
    groups = defaultdict(list)
    for path in directory.glob('*.shard*.*'):
        m = re.fullmatch(r'(.+)\.shard(\d+)(\..+)', path.name)
        if m:
            groups[m[1] + m[3]].append((int(m[2]), path))
    for name, files in sorted(groups.items()):
        files = [p for _, p in sorted(files)]
        target = directory / name
        if name.endswith('.parquet'):
            pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).to_parquet(target, index=False)
        elif name.endswith('.json'):
            rows = []
            for p in files:
                rows.extend(json.loads(p.read_text()))
            target.write_text(json.dumps(rows))
        elif name.endswith('.tsv'):
            pd.concat([pd.read_csv(p, sep='\t') for p in files], ignore_index=True).to_csv(target, sep='\t', index=False)
        else:
            raise ValueError(name)
        print('merged', len(files), '->', target, flush=True)
        for p in files:
            p.unlink()
