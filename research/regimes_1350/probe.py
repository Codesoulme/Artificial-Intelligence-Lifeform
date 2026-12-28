"""Verify equal prefixes before changing the relation between cues and quality."""
from pathlib import Path
import sys
from train import (read,save,pretrained,Reviewer,world,play,ARMS,MAIN,learned,phases,fingerprint)


def run(dest,seed,cfg):
    params=pretrained(seed)
    cal=learned(int(seed))
    records={}
    for k,u in zip(cfg['widths'],cfg['seeds']):
        stream=world(u,k)
        twin=list(stream)
        for j in (30,31):
            p,x,y,echo,cue=twin[j]
            twin[j]=(p,x,(y+1)%k,echo,cue)
        results={}
        for m in ARMS:
            agent=Reviewer(params,k,m,cal)
            schedule=results.get(MAIN,{}).get('prefix')
            known=phases(u) if m=='informed' else None
            prefix=play(agent,stream,32,schedule,known)
            state=agent.snapshot()
            assert agent.done==30 and len(agent.pending)==2
            twin_agent=Reviewer(params,k,m,cal)
            assert prefix==play(twin_agent,twin,32,schedule,known)
            assert state==twin_agent.snapshot()
            results[m]=dict(state=state,prefix=prefix,checksum=fingerprint(state))
        records[str(k)]=results
    save(dest,seed+'.json.gz',dict(params=fingerprint(params),cal=cal,records=records))
    print('Checked noisy calibration and pending requests',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,config_path=sys.argv[1:]
    run(Path(dest),seed,read(Path(config_path)))
