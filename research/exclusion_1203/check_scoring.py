"""Construct artificial scores solely to exercise the evaluation logic."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip,json
from audit import recount
from evaluate import regroup,probe,pre_feedback


def test(mode):
    with TemporaryDirectory() as tmp:
        root=Path(tmp);tables={};results={};seen=set()
        def vec(k):return [int(i==k) for i in range(4)]
        for cue in (34,35):
            axis=cue-34
            if mode=='reverse':axis=1-axis
            folder=root/f'282000-full-c{cue}';folder.mkdir();rows=[];table={}
            old=[[16+j//4,24+j%4,32] for j in range(16)]
            for x,z,_ in old:
                q=[x,z,cue]
                if x%4==z%4:seen.add(tuple(q))
                queries=[q,[x^2,z,cue],[x,z^2,cue],*old]
                for y in range(4):
                    answers=[y if q[axis]==s[axis] or mode=='copy' else (y+1)%4 for s in queries[:3]]
                    for a,v in zip(queries,answers):table[tuple(q),tuple(a),y]=(0,v)
                    previous=[vec(j%4) for j in range(16)]
                    rows.append(dict(question=q,queries=queries,prediction=vec(0),receipt=y,initial='a',updated='b',
                        frozen=[vec(0)]*3+previous,after=[vec(v) for v in answers]+previous))
            batches=[dict(start=i//4,checked=0,diff=0,storage=1,rows=rows[i:i+8]) for i in range(0,64,8)]
            (folder/'trace.json.gz').write_bytes(gzip.compress(json.dumps(dict(seed=282000,method='full',cue=cue,shared='model',batches=batches)).encode()))
            results[cue]=probe(root,282000,'full',cue,dict(shared='model',after=16,offlineDamage=0));tables[cue]=table
        for cue in (34,35):
            primary=results[cue];groups=regroup(primary,results[69-cue],seen,pre_feedback(root,282000,'full',cue))
            expected=recount(cue,tables,seen)
            assert json.loads(json.dumps([primary['metrics'],groups,primary['cases']]))==list(expected[:3])
            h=groups['held'];assert (h['joint'],h['wrong'],h['frozen'])==(48*(mode=='axis'),48*(mode=='reverse'),0)
            assert groups['trained']['joint']==16*(mode=='axis')
            print(mode,cue,dict(h))


if __name__=='__main__':
    for mode in ('axis','copy','reverse'):test(mode)
