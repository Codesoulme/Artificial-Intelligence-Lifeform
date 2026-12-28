"""Inspect only previously retained paths and observed lessons for each decision."""
from pathlib import Path
import sys
from train import read,save,archive,pool,episodes,local,recover,decide,ARMS


def run(dest,seed,cfg):
    src=archive(cfg['source'],seed+'.json.gz')
    orig=archive(cfg['source'],'fit.json')
    out={}
    for size in cfg['sizes']:
        bank=pool(size)
        for i,_,ids,seq in episodes(size,orig):
            tag=f'{size}/{i}'
            record=src[tag]
            assert ids==record['ids']
            rows,base=local([bank[j] for j in ids],record['ys'],size)
            bound=[a[0] if len(a)==1 else -1 for a in base]
            cases={}
            for m in ARMS:
                steps=record['results'][m if m in ('fixed','random') else 'learned']['steps']
                checks=0
                if m=='beam':
                    regions=steps[-1]['remaining']
                elif m=='local':
                    regions=[bound]
                else:
                    regions,checks=recover(rows,base,steps,m=='single')
                actions=decide(regions,seq)
                cases[m]=dict(regions=regions,checks=checks,actions=actions)
            out[tag]=cases
    save(dest,seed+'.json.gz',out)
    print('Recovered omitted ranges',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))