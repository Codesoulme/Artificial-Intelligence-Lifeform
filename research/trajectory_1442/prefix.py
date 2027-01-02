"""Reproduce the T1440 protocol on a fixed disjoint seed set."""
import gzip
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from retest_1440 import study

SEEDS = (1173203, 1174217, 1175231, 1176245)


def save(dest, name, data):
    dest.mkdir(exist_ok=True)
    out = dest / name
    packed = gzip.compress(study.encode(data), mtime=0)
    if not out.exists():
        out.write_bytes(packed)
    assert out.read_bytes() == packed


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed = int(sys.argv[1])
    assert not set(SEEDS).intersection(study.SEEDS)
    study.SEEDS = SEEDS
    doc = study.run(seed)
    assert doc['peak_error'] < 1.e-9
    save(Path(sys.argv[2]), f'{seed}.json.gz', doc)
