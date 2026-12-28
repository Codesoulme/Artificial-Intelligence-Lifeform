"""Seal pending work at period 32 without future receipts."""
from pathlib import Path
import sys
from train import (read,save,pretrained,Reviewer,world,play,ARMS,MAIN,fingerprint)


def run(dest,seed,cfg):
    params=pretrained(seed)
    records={}
    for k,u in zip(cfg['widths'],cfg['seeds']):
        stream=world(u,k)
        twin=list(stream)
        for j in (30,31):
            p,x,y,echo=stream[j]
            twin[j]=(p,x,(y+1)%k,echo)
        results={}
        for m in ARMS:
            agent=Reviewer(params,k,m)
            prefix=play(agent,stream,32,results.get(MAIN,{}).get('prefix'))
            state=agent.snapshot()
            assert agent.done==30 and len(agent.pending)==2
            twin_agent=Reviewer(params,k,m)
            assert prefix==play(twin_agent,twin,32,results.get(MAIN,{}).get('prefix'))
            assert state==twin_agent.snapshot()
            results[m]=dict(state=state,prefix=prefix,checksum=fingerprint(state))
        records[str(k)]=results
    save(dest,seed+'.json.gz',dict(params=fingerprint(params),records=records))
    print('Sealed pending requests',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,config_path=sys.argv[1:]
    run(Path(dest),seed,read(Path(config_path)))
