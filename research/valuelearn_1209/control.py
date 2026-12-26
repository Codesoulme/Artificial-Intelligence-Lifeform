"""Check the two native runs before reusing their equal-budget control."""
import gzip,json
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).resolve().parent
EX=HERE.parent/'exclusion_1203'
REF=EX/'results'
PAIR=HERE.parent/'cuepairs_1207/results'
LINK=HERE.parent/'valuepath_1208'
SEEDS=(282000,283000)
METHODS=('exclude','linked')


def verified(root,key):
    raw=(root/key).read_bytes();packed=key.endswith('.gz')
    if not packed:raw=raw.replace(b'\r\n',b'\n')
    assert sha256(raw).hexdigest()==json.loads((root/'records.json').read_bytes())[key]
    return json.loads(gzip.decompress(raw) if packed else raw)


def verify():
    assert json.loads((LINK/'results/score.json').read_bytes())['passed'] is True
    for s in SEEDS:
        prev=None
        for suffix in ['base/train.json',*[f'exclude-s{n}/train.json' for n in (24,48,72,96)],
                       'exclude-c34/trace.json.gz','exclude-c35/trace.json.gz']:
            key=f'{s}-{suffix}';a=verified(REF,key);b=verified(PAIR,key.replace('exclude','ordinary'))
            if key.endswith('.gz'):
                assert a['shared']==prev[0] and b.pop('method')=='ordinary' and a.pop('method')=='exclude' and a==b
            else:
                assert a['seed']==b['seed']==s
                fields=['finish','old','end']+(['begin','start','records'] if prev else ['warm'])
                assert all(a[k]==b[k] for k in fields)
                if prev:assert a['begin']==prev
                prev=a['finish']
    print('Native control verified against both archives.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    verify()
