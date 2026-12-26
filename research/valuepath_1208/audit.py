"""Verify the archive without importing the trainer, experiment, or scorer."""
import argparse,gzip,json,math
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
EX=HERE.parent/'exclusion_1203/results'
load=lambda p:json.loads(p.read_bytes())
sha=lambda b:sha256(b).hexdigest()


def near(a,b):
    assert np.shape(a)==np.shape(b) and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    assert np.allclose(a,b,rtol=1e-12,atol=1e-15)


def history(seed):
    manifest=load(EX/'records.json')
    def log(part):
        key=f'{seed}-{part}/train.json';raw=(EX/key).read_bytes().replace(b'\r\n',b'\n')
        assert sha(raw)==manifest[key]
        return json.loads(raw)
    base=log('base');prev=base['finish'];steps=[]
    assert len(base['warm'])==len(base['old'])==16
    correct=int((np.argmax(base['old'],1)==np.arange(16)%4).sum());assert correct>=15
    for n in range(24,97,24):
        part=log('exclude-s'+str(n));assert part['begin']==prev and part['end']==n
        steps+=part['records'];prev=part['finish']
    assert [r['step'] for r in steps]==list(range(1,97))
    return base['finish'][0],correct,steps


def events(r):
    a,b=r['singleEvidence'];c,d=r['doubleEvidence'];assert a==b and c==d
    assert (r['doubleLoss'],r['doubleTask'])==(c['loss'],c['details']['task'])
    assert (r['loss'],r['details'])==(a['loss'],a['details'])
    for e in (a,c):
        assert set(e['forward'])=={'scores','source','hidden','state','keys','anchors'}
        for sig in [*e['forward'].values(),e['outside'],e['nonvalue']]:assert len(bytes.fromhex(sig))==32
    f=r['timing'];z=np.asarray(r['scores']);assert z.shape==(3,2,4) and np.isfinite(z).all()
    assert sha(b'scores'+z.astype(np.float32).tobytes())==a['forward']['scores']
    assert np.array_equal(z,f['future']) and np.array_equal(z[:,0],np.array(f['changed'])[:,0])
    assert np.array_equal(z[2],f['offScores'][2]) and np.array_equal(z[2],f['changed'][2])
    assert f['futureState']==a['forward']['state'] and len({f['offState'],f['changedState'],f['futureState']})==3
    assert f['offGrad'][0]==f['offGrad'][1]
    assert np.array_equal(z[:,0].argmax(1),np.argmax(f['blind'],1))
    assert np.max(np.abs(z[:,0]-f['blind']))==f['firstError']<=1e-4
    # The negative row forbids the demonstrated answer, ignoring its unused alternative.
    q=z[:,1];probs=np.exp(q-q.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
    y=r['receipt'];p=probs[1];task=-math.log(probs[0,y]*sum(p[i] for i in range(4) if i!=y)*probs[2,r['rows'][2][3]])/3
    assert abs(task-r['details']['task'])<2e-5


def verify(root,score):
    passed=[];errors=[];gaps=[];recs=[]
    for seed in (282000,283000):
        initial,n,steps=history(seed);double=set()
        for cue in (34,35):
            k=f'{seed}-c{cue}';x=json.loads(gzip.decompress((root/k/'trace.json.gz').read_bytes()))
            assert (x['initial'],x['old'],x['seed'],x['cue'])==(initial,n,seed,cue)
            assert x['after']==[initial,x['double']] and len(x['trials'])==4;double.add(x['double'])
            for y,r in enumerate(x['trials']):
                step=next(v for v in steps if v['rows'][0][1][::2]==[16,cue] and v['rows'][0][2]==y)
                assert (r['step'],r['rows'],r['receipt'])==(step['step'],step['rows'],y)
                events(r)
            for layer in (2,4):
                group=score['groups'][k+'-m'+str(layer)];bases=[];incs=[]
                for y,(r,item) in enumerate(zip(x['trials'],group['batch'],strict=True)):
                    q=r['layers'][str(layer)];g=np.array(q['original']);d=np.array(q['connected'])-g
                    assert np.array_equal(d,q['added']) and d.shape==(64,)
                    rec=q['reconstructionError'];assert np.max(np.abs(g-q['auxiliary']))<=rec<=1e-10
                    bases.extend(g);incs.extend(d);a,b=map(np.linalg.norm,(g,d));gap=np.linalg.norm(d-q['single'])
                    assert (item['step'],item['receipt'])==(r['step'],y)
                    near([a,b,rec,gap],[item[p] for p in ('base','added','reconstruction','singleGap')]);gaps.append(gap);recs.append(rec)
                    if b:near(g@d/a/b,item['cosine'])
                    else:assert item['cosine'] is None
                    random=np.random.default_rng(seed+100*cue+10*y+layer).standard_normal(64)
                    for u,check,reported in zip((d/b if b else np.eye(64)[0],random/np.linalg.norm(random)),q['checks'],item['errors'],strict=True):
                        near(u,check['direction']);projected=np.stack((g,g+d,d))@u
                        fd=np.diff(check['samples'],axis=0)[0]*50000
                        near(projected,check['analytic']);near(fd,check['estimate'])
                        err=max(abs(fd-projected));assert err<=1e-7 and abs(check['error']-err)<1e-14 and abs(reported-err)<1e-14
                        errors.append(err)
                a,b=map(np.linalg.norm,(bases,incs));near([a,b,b/a],[group[p] for p in ('base','added','ratio')])
                passed.append(bool(b>=max(1e-7,a*1e-5)));assert passed[-1]==group['passed']
        assert len(double)==1
    assert len(score['groups'])==8 and len(errors)==64 and all(passed)==score['passed']
    near([max(errors),max(gaps),max(recs)],[score[k] for k in ('maxDerivative','maxSingleGap','maxReconstruction')])


def audit(root):
    for name,sig in load(STORE/'sources.json').items():
        path=HERE.parents[1]/name
        if name.startswith('core/') and not path.is_file():path=HERE.parents[1]/'github_core'/name
        assert sha(path.read_bytes().replace(b'\r\n',b'\n'))==sig,name
    records=load(STORE/'records.json');assert len(records)==4
    for key,sig in records.items():assert sha((root/key/'trace.json.gz').read_bytes())==sig
    score=load(STORE/'score.json');verify(root,score)
    print('Verified 16 batches, 32 gradients and 192 directional derivatives. Gates:',score['passed'])


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,nargs='?',default=STORE)
    audit(cli.parse_args().root)
