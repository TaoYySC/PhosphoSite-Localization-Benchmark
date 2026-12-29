"""merge_dirs.py <data_dir>: concatenate data_dir/shardK/*.parquet into data_dir/*.parquet and remove the shard dirs."""
import shutil, sys
from pathlib import Path
import pandas as pd
d=Path(sys.argv[1]); shards=sorted(d.glob('shard*'),key=lambda p:int(p.name[5:]))
names=sorted({f.name for s in shards for f in s.glob('*.parquet')})
for n in names:
    pd.concat([pd.read_parquet(s/n) for s in shards if (s/n).exists()],ignore_index=True).to_parquet(d/n,index=False); print('merged',n,flush=True)
for s in shards: shutil.rmtree(s)
