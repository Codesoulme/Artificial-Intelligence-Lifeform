"""The feedforward network predicts six transitions without candidate filtering."""
from pathlib import Path
import sys
from train import SEEDS,read,save,fitnet,logits,features,generate,records,MODES,np


def run(dest,seed,config):
    u=config['seeds'][SEEDS.index(int(seed))]
    teach,answers,labels=generate(u,config)
    cfg,qs,bits,actual=records(seed)
    scores={}
    stats={}
    learned={}
    for mode in MODES:
        x=features(teach,answers,mode)
        params=fitnet(x,labels,u,config['epochs'])
        stats[mode]=int(((logits(params,x)>0)==labels).sum())
        learned[mode]=[a.tolist() for a in params]
        scores[mode]=logits(params,features(qs,bits,mode)).tolist()
        if mode=='full':
            scores['shift']=logits(params,features(qs,np.roll(bits,-1,axis=1),mode)).tolist()
            replay=logits(params,features(qs[cfg['people']],actual,mode)).tolist()
    save(dest,seed+'.json.gz',dict(learned=learned,stats=stats,scores=scores,replay=replay,
        teach=teach.tolist(),answers=answers.tolist(),labels=labels.tolist()))
    print('Checked trained regressors',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))