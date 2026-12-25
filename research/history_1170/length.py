"""Post-hoc control. Preserve length and last bit while removing all earlier outcomes."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
import study1170 as net
import numpy as np


def collapse(h):
    return 1 if h == 1 else (1 << (h.bit_length()-1)) + (h & 1)


def main(dest):
    report = json.loads((dest/'report.json').read_bytes())
    original = report['fit']
    count, yes = [np.zeros((2,32),int) for _ in range(2)]
    for c in (0,1):
        for h in range(1,32):
            idx = collapse(h)
            count[c,idx] += original['count'][c][h]
            yes[c,idx] += original['yes'][c][h]
    assert count.sum() == 12288 and yes.sum() == np.sum(original['yes'])
    control = net.train(count, yes)
    control.update(count=count.tolist(), yes=yes.tolist())
    freq = (yes+1)/(count+2)
    idx = np.array([collapse(h) for h in range(1,32)])[:,None].repeat(2,axis=1)
    prob = net.rnn(idx, control).T
    totals, examples = {}, {}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        ws = {s:json.loads(next(f)) for s in report['seeds']}
        for line in f:
            prefix,s,q,ans,codes,traces = json.loads(line)
            w = ws[s]
            if s%32 == 0:
                net.guard()
            branch = prefix.split('/')[1]
            y = w['truth'][branch]
            row = totals.setdefault(prefix, [0]*7)
            for t, items in enumerate(w['votes']):
                for i, votes in enumerate(items):
                    c = int(len(set(votes))>1)
                    h = codes[t][c]
                    # Independently derive the control index from delivered votes.
                    known = [ans[j] for j in range(t-2) if int(len(set(w['votes'][j][q[j]]))>1)==c]
                    length = min(len(known),4)
                    key = 2**length + (known[-1] if length else 0)
                    assert key == collapse(h)
                    majority = sorted(votes)[1]
                    target = int(majority == y[t][i])
                    simple = int(prob[c,h-1] >= .5)
                    table = int(freq[c,key] >= .5)
                    full = int(traces['rnn'][1][t][i] == majority)
                    short = int(traces['masked'][1][t][i] == majority)
                    row[0] += int(full != target)
                    row[1] += int(simple != target)
                    row[2] += int(table != target)
                    row[3] += int(short != target)
                    row[4] += int(full == target and simple != target)
                    row[5] += int(full != target and simple == target)
                    row[6] += int(simple != table)
                    if simple != full:
                        outcome = 'help' if full == target else 'harm'
                        examples.setdefault(prefix+'/'+outcome, dict(seed=s,t=t,address=i,kind=c,
                            history=known[-4:],target=target,full=full,control=simple))
    for prefix,v in totals.items():
        assert v[0] == report['totals'][prefix+'/rnn'][1] and v[3] == report['totals'][prefix+'/masked'][1]
        assert v[0]-v[1] == v[5]-v[4]
    net.old.write(dest/'length.json',dict(fit=control, totals=totals, examples=examples,
                  columns=['full','length_rnn','length_table','masked','help','harm','control_disagree'],
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(totals)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
