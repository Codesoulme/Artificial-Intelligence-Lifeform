"""Recompute the exact oracle bounds with only the Python standard library."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from window1143 import evaluate,solve


def rows(n):return json.loads((ROOT/f'report_{n}.json').read_bytes())


def main():
    if not __debug__:raise SystemExit('Enable assertions')
    loose=solve(check=True);tight=evaluate(check=True);assert tight==rows(1143)
    observed=rows(1139);reference=rows(1142)
    for name,v in loose.items():
        for group in ('full','sparse'):
            measured=sum(r['groups'][group][name]['arms']['online']['current'] for r in observed)/3
            v[group]=dict(observed=measured,difference=v['budget']-measured)
        assert v==reference[name]
        a=tight[name]
        print(f"{name:12} expected budget {v['budget']:.2%}   fixed windows {a['current']:.2%}   miss floor {a['miss_bound']:.2%}")
    print('All theoretical results matched. The reference is the true prior direction, not personal predictions.')


if __name__=='__main__':main()
