"""Regenerate the teaching questions for one archived world."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from trajectory_1442.prefix import SEEDS as DEV, save
from retest_1440.study import SEEDS as HIST, candidates, questions96
from stateonly_1420.train import labels


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed = int(sys.argv[1])
    assert seed in DEV+HIST
    roles = candidates(seed)[0].reshape(-1,16,4)
    text = questions96(seed+14460000,roles,labels(seed+500000),'extra')
    assert len(text)==288*8*16
    save(Path(sys.argv[2]),f'text-{seed}.json.gz',text)
