"""Reproduce with python demo.py OUTPUT. No file is overwritten."""
from pathlib import Path
import json
import os
import subprocess
import sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent))
from journey import ARMS, Backbone, Person, digest, encode, passed, public_seed, record, score, segment, snapshot, world


def put(path, obj):
    with path.open('xb') as f:
        f.write(encode(obj)+b'\n')


def check(first, second, factory=public_seed, correlated=False):
    seed = first['seed']
    scene = world(seed, correlated)
    for arm in ARMS:
        b = Backbone(factory(seed)) if arm in ('core','frozen') else None
        data = snapshot(first)['snapshots'][arm]
        bad = {**data['state'], 'seed':seed+1}
        try:
            Person.restore(bad, data['sha256'], arm, seed, b)
        except ValueError:
            pass
        else:
            raise AssertionError('corrupt snapshot')
        trace = first['rows'][arm]['trace']+second['rows'][arm]['trace']
        # Replay from birth without restoring, retaining the original live object.
        p = Person(arm, seed, b)
        assert record(p, scene, 'birth') == trace[0]
        p.teach_rules([r[:3] for r in scene['train']], [r[-1] for r in scene['train']])
        assert record(p, scene, 'rules') == trace[1]
        p.lesson(scene['keys'][:8], scene['values'][:8])
        assert record(p, scene, 'skill2') == trace[2]
        for j, (claim, replies) in enumerate(scene['notices']):
            p.notice(scene['keys'][0], claim, lambda key,i: replies[i])
            assert record(p, scene, ('false','correction')[j]) == trace[j+3]
        assert record(p, scene, 'restore') == trace[5]
        p.lesson(scene['keys'][8:], scene['values'][8:])
        assert record(p, scene, 'continue') == trace[6]
        p.events = []
        blind = record(p, scene, 'blank')
        assert all(blind[k] == trace[6][k] for k in ('rules','places'))
    return score(first, second, correlated)


def main():
    if not __debug__:
        raise SystemExit('Run without -O')
    correlated = '--correlated' in sys.argv
    if correlated:
        sys.argv.remove('--correlated')
    if len(sys.argv) not in (2, 3, 4):
        raise SystemExit('python demo.py NEW_DIRECTORY [seed]')
    dest = Path(sys.argv[1]).resolve()
    seed = int(sys.argv[2]) if len(sys.argv)>2 else 112800
    if len(sys.argv)==4:
        if sys.argv[3]=='before':
            first = segment(seed, correlated=correlated)
            put(dest/'before.json', first)
            put(dest/'snapshot.json', snapshot(first))
        elif sys.argv[3]=='after':
            saved = json.loads((dest/'snapshot.json').read_bytes())
            put(dest/'after.json', segment(seed, saved, correlated=correlated))
        else:
            raise ValueError('phase')
        return
    dest.mkdir(parents=True, exist_ok=False)
    for phase in ('before', 'after'):
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(dest),str(seed),phase]+(['--correlated'] if correlated else []),check=True)
    first, second = [json.loads((dest/(s+'.json')).read_bytes()) for s in ('before','after')]
    results = check(first, second, correlated=correlated)
    put(dest/'world.json',world(seed, correlated))
    put(dest/'results.json',results)
    for arm, r in results.items():
        print(arm,'novel',r['novel'],'/32; locations',r['skill2'],'/8; wrong write',r['false_write'],
              'missed',r['missed'],'restart',r['restart'],'continued',r['continued'],'/2')
    print('Core criteria:',passed(results),'| replay verified |',dest)


if __name__=='__main__':
    main()
