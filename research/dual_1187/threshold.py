"""Threshold analysis, using only saved predictions. No fitting, no retuning."""
import gzip,json,sys
from pathlib import Path


def run(folder):
    data=json.loads(gzip.decompress((folder/'events.json.gz').read_bytes()))
    summary={}
    for a in ('return','swap','stable','partial','long','flat'):
        start=10 if a=='long' else 11
        rows=[]
        for seed,world in data.items():
            if (folder/'STOP').exists() or (Path(__file__).parent/'STOP').exists():raise SystemExit('STOP')
            entry=world[a];log=entry['traces']
            for t in range(start,16):
                j,pause,y,p0,p1,alpha=log['dual_choose'][t]
                other=1-j
                f=log['full_replay'][t][3+other]
                b=log['slow_replay'][t][3+other]
                if f<=.25 or b>.25:continue
                minimum=(f-.25)/(f-b)
                weight=1-alpha
                assert 0<minimum<=1 and 0<weight<1
                assert (weight>=minimum)==(not pause)
                assert (b!=.25 or pause)
                rows.append(dict(seed=int(seed),step=t+1,source=entry['rows'][t][0][other],
                    old_correct=not entry['rows'][t][2][other],slow=b,fast=f,required=minimum,
                    assigned=weight,used=not pause))
        groups={}
        for key,subset in [('boundary',[x for x in rows if x['slow']==.25]),
                           ('interior',[x for x in rows if x['slow']<.25])]:
            groups[key]=dict(n=len(subset),correct=sum(x['old_correct'] for x in subset),
                used=sum(x['used'] for x in subset),used_correct=sum(x['used'] and x['old_correct'] for x in subset),
                required=sum(x['required'] for x in subset)/len(subset) if subset else None,
                assigned=sum(x['assigned'] for x in subset)/len(subset) if subset else None)
        print(a,groups,flush=True)
        summary[a]=dict(groups=groups,rows=rows)
    return summary


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    folder=Path(sys.argv[1]);values=run(folder);target=folder/'threshold.json'
    if target.exists():assert json.loads(target.read_bytes())==values
    else:
        with target.open('x',encoding='utf8',newline='\n') as f:
            json.dump(values,f,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
