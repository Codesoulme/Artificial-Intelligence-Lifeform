"""Resource-only half-shard. Run the locked training and session functions unchanged."""
import sys
from pathlib import Path
folder,dest,b,s,part=sys.argv[1:]
sys.path.insert(0,str(Path(folder).resolve()))
import run
batch,shard,half=map(int,(b,s,part))
assert batch in (0,1) and shard in (0,1) and half in (0,1)
# Limit only the outer eight-world loop. All other ranges, including the
# 16 training steps and 9 prediction checkpoints, keep their original bounds.
visited=[]
def subset(*bounds):
    if bounds==(8*shard,8*shard+8):
        first=8*shard+4*half
        visited.append(first)
        return range(first,first+4)
    return range(*bounds)
run.range=subset
run.run(Path(dest),batch,shard)
assert visited==[8*shard+4*half]
