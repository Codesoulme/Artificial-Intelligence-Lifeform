"""Upgrade a T1140 individual in place, retaining live addresses and pending inquiries."""
import numpy as np
from person import Backbone,Person,public_seed,digest,encode
from trust1151 import revise,combine,forecast,forward,signals,state,Channel,advance,repair,policy
from recurrent1133 import quantize,PART
from probe1131 import generate
from continue1140 import score

BOUNDARY=48
CUT=50
SCENES=('steady','change')


def timeline(i,answers,questions,branch):
    """Simulator only. The learner has no access to truth or the branch label."""
    initial=np.array(answers[-1]['values']);d=generate(2100+i,initial)
    rng=np.random.default_rng(115200+i);age=rng.random(96)<.3;age[0]=False
    u=rng.random(96);offset=rng.integers(1,4,size=96);values=initial.copy()
    past=[np.array(a['values']) for a in answers[-3:]]
    truth=[];steps=[];due=[a['values'][q['key']] for a,q in zip(answers[-3:],questions[-3:])]
    for t in range(96):
        k=int(d['keys'][t,0]);p=(0. if age[t] else 5/14) if branch=='change' and t>=BOUNDARY else (.75 if age[t] else 1/28)
        if t and u[t]<p:values[k]=(values[k]+offset[t])%4
        now=int(values[k]);prev=int(past[-3][k]);past.append(values.copy());due.append(now)
        raw=int(d['truth'][t,0,k]);msg=(int(d['claim'][t,0])-raw+now)%4
        err=d['votes'][t,0]!=d['valid'][t,0]
        bits=[(PART[4:7,x,None]^err[None,:]).tolist() for x in (prev if age[t] else now,now)]
        steps.append(dict(t=t,key=k,claim=msg,age=bool(age[t]),explore=int(d['explore'][t,0]),due=due[t],bits=bits))
        truth.append(dict(values=values.tolist(),affected=bool(age[t] and prev!=now)))
    return steps,truth


def observe(items):
    for item in items:
        def resolve(query):return int(query==item['due'])
        def sensor(act,sel):return np.asarray(item['bits'][int(act)])[np.arange(3),sel]
        yield item['t'],item['key'],item['claim'],item['age'],item['explore'],resolve,sensor


def migrate(saved,public,weights):
    original=saved['snapshot'];assert digest(original)==saved['sha256'] and original['t']==96 and original['arm']=='online'
    assert original['public']==digest(public) and not original['state']['events']
    extra=original['extra'];pending=[]
    for j in range(3):
        k,q=extra['ring'][j][0][:2];pending.append(dict(t=j-3,key=k,query=q))
    return dict(t=0,origin=saved['sha256'],state=original['state'],weights=digest(weights),public=digest(public),
                channels={k:extra[k] for k in ('hits','count','ring')},pending=pending,used=False,
                kept=0.,fresh=0.,last=0.,logit=0.,arm=None)


class Rows:
    def __init__(self,record,public,table):
        b=Backbone(public_seed(record['seed']));self.p=Person.restore(record,digest(record),'core',record['seed'],b)
        self.keys=public['keys'];self.b=b;self.norms=np.linalg.norm(b.x,axis=1)
        self.inv=np.linalg.inv(b.readout[:,:3]-b.readout[:,3:]);self.peak=0.;self.refused=[];self.table=None
        if table:self.table=np.concatenate([self.read(k) for k in range(10)])

    def read(self,k):
        if self.table is not None:return self.table[[k]]
        j=self.keys[k];z=self.b.b[j]+self.norms[j]*(self.p.places[j].astype(float)@self.b.readout)
        return ((z-z[3])/.125)[None,:]

    def write(self,t,k,z):
        if self.table is not None:
            self.table[k]=z[0]-z[0,3];return
        j=self.keys[k];target=.125*(z[0,:3]-z[0,3]);b=self.b
        candidate=self.p.places.copy();candidate[j]=(target-(b.b[j,:3]-b.b[j,3]))@self.inv/self.norms[j]
        norm=float(np.linalg.norm(candidate.astype(float)));self.peak=max(norm,self.peak)
        if norm>3.6:self.refused.append([t,k]);return
        self.p.places=candidate;np.testing.assert_allclose(.125*self.read(k)[0,:3],target,rtol=0.,atol=2.e-5)

    def answers(self):
        if self.table is not None:return self.table.argmax(1).tolist()
        actual=self.p.directions(self.keys).tolist();assert actual==[int(self.read(k).argmax()) for k in range(10)]
        return actual


def segment(start,expected,weights,public,stream,arm,tick=lambda:None,table=False):
    if expected!=digest(start) or start['public']!=digest(public) or start['weights']!=digest(weights):raise ValueError('dependency mismatch')
    if start['arm'] is not None and start['arm']!=arm:raise ValueError('changed strategy')
    rows=Rows(start['state'],public,table);p=rows.p;questions=public['questions'];rules=p.transitions(questions).tolist();assert not p.events
    w={k:np.asarray(v) for k,v in weights.items()};chan=Channel(1)
    for k,v in chan.state().items():v[:]=np.asarray(start['channels'][k],dtype=v.dtype)
    kept,fresh,last,logit=(np.array([start[k]],float) for k in ('kept','fresh','last','logit'))
    import copy
    pending=copy.deepcopy(start['pending']);used=np.array([start['used']]);trace=[];initial=places=rows.answers();repeat=0
    for t,j,msg,age,explore,resolve,sensor in stream:
        tick();assert t==start['t']+len(trace) and len(pending)==3
        if t%4==0:used.fill(False)
        if t==BOUNDARY:fresh.fill(0.);logit.fill(0.)
        act=policy('active',t%4,used,np.array([age]),np.array([places[j]!=msg]));used|=act
        old=pending.pop(0);k=old['key'];assert old['t']==t-3
        y=np.array([resolve(old['query'])]);before=p.places.copy()
        obs=advance(chan,96+t,np.array([j]),np.array([msg]),y,np.array([explore]),np.array([age]),act,lambda sel:sensor(act[0],sel))
        assert obs['past'][0]==k and obs['msg'][0]==old['query']
        if old['t']>=BOUNDARY:logit=revise(logit,np.asarray([old['probs']]),y)
        use_y=y if old['t']>=0 else np.array([-1]);u=signals(last,np.array([old.get('age',0.)]),use_y,'context')
        kept=state(w,kept,u)[0];fresh=state(w,fresh,u)[0];s,alpha=combine(arm,logit,kept,fresh);last=np.array([2.*age-1])
        later=[item for item in pending if item['key']==k]
        if old['t']<0:
            if obs['apply'][0]>=0:rows.write(t,k,repair(rows.read(k),obs['msg'],y)[0])
        else:
            assert bool(later)==('shadow' in old)
            z=np.asarray([old['shadow']]) if later else rows.read(k)
            rows.write(t,k,repair(z,obs['msg'],y)[0])
            for idx,h in enumerate(later):
                z=forward(w,np.asarray([h['x']]),rows.read(k),np.array([h['s']]))[0]
                rows.write(t,k,quantize(z));repeat+=1
                if idx+1<len(later):h['shadow']=rows.read(k)[0].tolist()
        prior=int(rows.read(j).argmax());chan.ring[(96+t)%3,0,1]=prior
        for h in reversed(pending):
            if h['key']==j:
                if h['t']>=0:h['shadow']=rows.read(j)[0].tolist()
                break
        z,probs=forecast(w,obs['x'],rows.read(j),np.array([prior]),kept,fresh,s);rows.write(t,j,quantize(z))
        pending.append(dict(t=t,key=j,query=prior,x=obs['x'][0].tolist(),age=float(last[0]),s=float(s[0]),probs=probs[0].tolist()))
        changed=np.flatnonzero((before!=p.places).any(1)).tolist();assert set(changed)<={rows.keys[j],rows.keys[k]}
        places=rows.answers();trace.append(dict(t=t,key=j,claim=msg,prior=prior,places=places,changed=changed,refresh=bool(act[0]),age=age,
            query=prior,settled=old['query'],past=k,feedback=int(y[0]),sources=obs['sel'][0].tolist(),bits=obs['bits'][0].tolist(),
            weight=float(alpha[0]),context=float(s[0]),row_sha=digest(p.places.tolist()) if not table else None))
    assert p.transitions(questions).tolist()==rules
    result=dict(trace=trace,initial=initial,rules=rules,refused=rows.refused,peak=rows.peak,replays=repeat)
    if table:return result
    end={**start,'t':t+1,'state':p.state(),'channels':{k:v.tolist() for k,v in chan.state().items()},'pending':pending,'used':bool(used[0]),
         'kept':float(kept[0]),'fresh':float(fresh[0]),'last':float(last[0]),'logit':float(logit[0]),'arm':arm if t>=BOUNDARY else None}
    assert all(('shadow' in h)==any(q['key']==h['key'] for q in pending[l+1:]) for l,h in enumerate(pending) if h['t']>=0)
    result.update(snapshot=end,sha256=digest(end),bytes=len(encode(end)))
    return result


def evaluate(trace,truth):
    q=score(trace,truth);late=0;early=0
    for t in range(48,96):
        row=trace[t];k=row['key'];right=int(row['places'][k]==truth[t]['values'][k]);late+=right
        if t<64:early+=right
    return dict(**q,post=late,early=early)
