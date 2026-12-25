"""Each learner receives only its own three sensor responses per time step."""
import numpy as np
from probe1131 import generate,N,T,LAG
from mix1135 import scene
from recurrent1133 import EYE,PART,Channel,visible,repair,stats,model as old_model
from shift1134 import interval
from age1137 import policy
from temporal import model,learn_loss,initialize

CONDITIONS=('on_change','delay','reverse')
GROUPS=('full','sparse')
ARMS={'temporal':('temporal','active'),'blind':('blind','active'),'linear':('linear','active'),
      'old':('old','active'),'age':('temporal','age'),'clock':('temporal','clock'),
      'none':('temporal','none'),'all':('temporal','all'),'blind_clock':('blind','clock'),
      'blind_none':('blind','none'),'blind_all':('blind','all')}


def setup(i,training):
    seed=(700 if training else 800)+i
    rng=np.random.default_rng(1138000+seed);original=rng.integers(4,size=10)
    init=original.copy();init[0]=(init[0]+rng.integers(1,4))%4
    d=generate(seed,original);env=scene(d,1138100+seed);r=np.arange(N);t=np.arange(T)[:,None]
    last=d['truth'][np.maximum(0,t-1),r,d['keys']]
    env['reverse']=rng.random(last.shape)<np.where(last!=env['current'],.1,.9)
    env['random_slot']=rng.integers(4,size=(T//4,N))
    return d,env,init


def advance(chan,t,key,claim,feedback,explore,age,act,read):
    p=chan.ask(t,key,claim,feedback,explore,read)
    extras=np.broadcast_to(np.column_stack([age,act])[:,None,:],(len(key),4,2))
    p['x']=np.concatenate([p['x'],extras],2)
    return p


def observe(d,env,t,g,age,act,channel):
    r=np.arange(N);k=d['keys'][t];claim=d['claim'][t];y=visible(d,g,t,r)
    def read(sel):
        sample=np.where(age&~act,env['past'][t],env['current'][t])
        err=d['votes'][t,r[:,None],sel]!=d['valid'][t,:,None]
        return PART[4:7,sample].T^err
    return advance(channel,t,k,claim,y,d['explore'][t],age,act,read)


def curriculum(i):
    d,env,init=setup(i,True);groups=[]
    for g,c in (('full','on_change'),('sparse','on_change'),('full','delay')):
        chan=Channel(N);group=[]
        for t in range(T):
            act=env['random_slot'][t//4]==t%4
            group.append(observe(d,env,t,g,env[c][t],act,chan))
        for t,p in enumerate(group):p['target']=group[t+LAG]['y'] if t+LAG<T else np.full(N,-1)
        groups.append(group)
    data=[{k:np.concatenate([g[t][k] for g in groups]) for k in groups[0][t]} for t in range(T)]
    return data,np.tile(init,(3*N,1))


def train(i,tick=lambda:None):
    data,init=curriculum(i);bank={};detail={};seed=1138200+i
    for arm in ('temporal','linear','blind'):
        w=initialize(seed,arm=='linear');rng=np.random.default_rng(seed+40)
        if arm=='blind':
            for e in data:e['x'][:,:,8:10]=0.
        m={k:np.zeros_like(v) for k,v in w.items()};v={k:b.copy() for k,b in m.items()}
        direction={k:rng.normal(size=b.shape) for k,b in w.items()}
        def f(s):return learn_loss({k:b+s*direction[k] for k,b in w.items()},data,init,False)
        eps=1.e-5;initial,g=learn_loss(w,data,init)
        err=abs((f(eps)-f(-eps))/(2*eps)-sum((g[k]*direction[k]).sum() for k in w));assert err<1.e-6
        for j in range(1,81):
            tick();_,g=learn_loss(w,data,init)
            for k in w:
                m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
                w[k]-=.035*(m[k]/(1-.9**j))/(np.sqrt(v[k]/(1-.999**j))+1.e-8)
        bank[arm]=w;detail[arm]=dict(initial=float(initial),final=float(f(0)),gradient=float(err),
            labels=int(sum((e['target']>=0).sum() for e in data)))
    return bank,detail


def process(w,kind,rule,init,frames,tick=lambda:None):
    n=len(init);r=np.arange(n);mem=3*EYE[init];chan=Channel(n);out=[]
    for t,(key,claim,y,explore,age,sensor) in enumerate(frames):
        if not t%24:tick()
        if not t%4:used=np.zeros(n,bool)
        # Use the state at the end of the preceding step, before today's adjudication.
        act=policy(rule,t%4,used,age,mem[r,key].argmax(1)!=claim);used|=act
        p=advance(chan,t,key,claim,y,explore,age,act,lambda sel:sensor(act,sel))
        past=p['past'];before=mem[r,past].argmax(1)
        mem[r,past]=repair(mem[r,past],p['msg'],p['apply'])[0]
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1);x=p['x']
        if kind=='blind':x[:,:,8:]=0.
        if kind=='old':z=old_model(w,x[:,:,:8],mem[r,key])[0]
        else:z=model(w,x,mem[r,key])[0]
        mem[r,key]=z
        out.append(np.column_stack([before,mid,prior,mem.argmax(2),act,p['sel'],p['bits']]).astype('i1'))
    return np.stack(out)


def frames(d,env,g,c,replay=None):
    r=np.arange(N)
    for t in range(T):
        age=env[c][t]
        def sensor(act,sel):
            if replay is not None:
                assert np.array_equal(replay[t,:,13],act) and np.array_equal(replay[t,:,14:17],sel)
                return replay[t,:,17:20].astype(bool)
            sample=np.where(age&~act,env['past'][t],env['current'][t])
            err=d['votes'][t,r[:,None],sel]!=d['valid'][t,:,None]
            return PART[4:7,sample].T^err
        yield d['keys'][t],d['claim'][t],visible(d,g,t,r),d['explore'][t],age,sensor


def evaluate(i,bank,tick=lambda:None,check=False):
    d,env,init=setup(i,False);init=np.tile(init,(N,1));out={};passed=True
    t=np.arange(T)[:,None];r=np.arange(N)
    for g in GROUPS:
        out[g]={}
        for c in CONDITIONS:
            a=env[c]&(env['current']!=env['past']);result={};late={};ticks=[]
            for arm,(kind,rule) in ARMS.items():
                tick();tr=process(bank[kind],kind,rule,init,frames(d,env,g,c),tick)
                act=tr[:,:,13].astype(bool);assert np.all(act.reshape(-1,4,N).sum(1)==(0 if rule=='none' else 4 if rule=='all' else 1))
                if check and arm=='temporal':
                    replay=process(bank[kind],kind,rule,init,frames(d,env,g,c,tr),tick)
                    np.testing.assert_array_equal(replay,tr)
                    # Pairwise direction swap by xor permutes claims and complements specific predicates only.
                    flip=PART[4:7,0]!=PART[4:7,3];changed=tr.copy();changed[:,:,17:20]^=flip.astype('i1')
                    remapped=((k,m^3,y,x,z,s) for k,m,y,x,z,s in frames(d,env,g,c,changed))
                    perm=process(bank[kind],kind,rule,init^3,remapped,tick)
                    assert np.array_equal(perm[:,:,:13],tr[:,:,:13]^3)
                score,late[arm]=stats(d,tr[:,:,:13]);pred=tr[t,r,3+d['keys']];right=pred==env['current']
                score.update(hit=int((right&a).sum()),affected=int(a.sum()),current=float(right.mean()),
                    refreshed=int(act.sum()),covered=int((act&a).sum()),old=int(((pred==env['past'])&a).sum()))
                result[arm]=score
            for arm in result:result[arm]['diff']=interval(late['temporal']-late[arm])
            q=result['temporal'];gate=q['late']>.9 and q['hit']>.6*q['affected'] and q['wrong']<=.05*q['negative'] and q['miss']<=.10*q['need'] and min(result[k]['diff'][0] for k in ('blind','linear'))>0
            out[g][c]=dict(arms=result,passed=bool(gate));passed=passed and gate
    return dict(groups=out,passed=bool(passed))
