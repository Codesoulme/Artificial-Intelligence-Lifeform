"""Online alignment and local correction on frozen neural reads."""
from pathlib import Path
import sys
from train import PERMS,transform,load,read,save,FAULTS


class Tracker:
    def __init__(self,vocab,mem):
        self.vocab=set(vocab)
        self.mem=mem
        self.maps=[tuple(transform(x,p) for x in range(16)) for p in PERMS]
        self.alive=list(range(len(self.maps)))
        self.fault=[0]*len(self.maps)
        self.initial=None
        self.num=0
        self.personal={}

    def ask(self,x):
        possibles={p[x] for p in self.maps}&self.vocab
        return len(possibles)>1 and self.num<3

    def predict(self,x,pair):
        known=any(p[x] in self.vocab for p in self.maps)
        if known:
            self.alive=[i for i in self.alive if self.maps[i][x] in self.vocab]
        if pair is not None:
            self.num+=1
            if self.initial is None:
                self.initial=(x,pair)
            for i in self.alive:
                self.fault[i]+=int(self.maps[i][x]!=pair)
        robust=[i for i in self.alive if self.fault[i]<=1]
        strict=[i for i in self.alive if not self.fault[i]]
        first=[i for i in self.alive if self.initial is None or self.maps[i][self.initial[0]]==self.initial[1]]
        def infer(indices):
            values={self.mem[self.maps[i][x]] for i in indices} if known else set()
            return next(iter(values)) if len(values)==1 else None
        raw=infer(robust)
        actions={name:self.personal.get(x,infer(indices)) for name,indices in
                 [('robust',robust),('strict',strict),('first',first),('none',self.alive)]}
        actions.update(local=self.personal.get(x),frozen=raw)
        return dict(actions=actions,novel=not known,conflict=not strict,
                    split=known and bool(robust) and raw is None,empty=not robust)

    def teach(self,x,value):
        self.personal[x]=value


def run(dest,seed,fit):
    data=load(seed+'.json.gz')['groups'][0]['steps'][34]['reads']
    memories=[[max(range(4),key=lambda k:a[k]+b[k]) for a,b in r['score'][:16]] for r in data]
    rows={}
    for n,episode in enumerate(fit['streams']):
        for j,mem in enumerate(memories):
            for f,bad in enumerate(FAULTS):
                for drift in range(2):
                    learner=Tracker(fit['vocab'],mem)
                    events=[]
                    for i,(x,s) in enumerate(zip(episode['target'],episode['source'])):
                        pair=None
                        if learner.ask(x):
                            pair=8-s if learner.num+1 in bad else s
                        rec=learner.predict(x,pair)
                        reply=None
                        if 10<=i<15 and s in (0,3):
                            reply=(j+n)%2 if s==0 else mem[s]^drift
                            learner.teach(x,reply)
                        events.append(dict(pair=pair,reply=reply,**rec))
                    rows[f'{n}/{j}/{f}/{drift}']=events
    save(dest,seed+'.json.gz',dict(memories=memories,rows=rows))
    print('Sequential traces',len(rows))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
