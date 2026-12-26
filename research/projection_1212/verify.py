"""Reconstruct all T1212 decisions from the saved four-class scores. Standard library only."""
from pathlib import Path
import hashlib,json,math,sys
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'cuepool_1210'
sys.path.insert(0,str(REF))
from audit import table,recount,best,load,equal,gap


def verify(root,score):
    results={};passed=True;derivatives=[];errors=[]
    for seed in (282000,283000):
        methods={};both={};pairs={}
        history=sum((load(REF/f'results/{seed}-cue-s{i}/train.json')['records'] for i in (24,48,72,96)),[])
        seen={tuple(x['rows'][0][1]) for x in history};assert len(seen)==8
        for arm in ('constant','cue'):
            check=load(root/f'{seed}-{arm}-check/check.json')
            gate=load(REF/f'results/{seed}-{arm}-s96/train.json')
            assert check['gate']==gate['records'][-1]['after'] and check['shared']==gate['shared']
            assert check['arm']==arm and check['seed']==seed
            for c,t in zip((34,35),check['trials'],strict=True):
                assert t['cue']==c and history[t['step']-1]['rows']==t['rows'] and t['rows'][0][1][2]==c
                a=t['active'];b=t['reference'];f=t['feedback'];per=t['permuted']
                assert a['state']==b['state']==per['state']!=f['state'] and t['initial']==t['off']['state']!=a['state']
                assert a['keys']==b['keys'] and a['scores']==per['scores'] and a['scores'][2]==b['scores'][2]
                assert all(x[0]==y[0]==z[0] for x,y,z in zip(a['scores'],b['scores'],f['scores'],strict=True))
                assert a['scores']!=f['scores'] and t['diff']>0 and abs(gap(a['scores'],b['scores'])-t['diff'])<=1e-6
                for k in ('m2','m4'):
                    g,r=t['checks'][k];assert abs(g['norm']-g['analytic'])<=1e-12 and g['norm']>=1e-8
                    for d in (g,r):
                        lo,hi=d['samples'];err=abs((hi-lo)/2e-5-d['analytic']);assert err==d['error']<=1e-7
                        derivatives.append(err)
            prev=None
            for end in (24,48,72,96):
                block=load(root/f'{seed}-{arm}-s{end}/train.json')
                assert block['identity']=={k:check[k] for k in ('seed','arm','shared','gate')}
                assert (block['start'],block['end'])==(end-24,end)
                if prev is None:
                    z=hashlib.sha256(b'm2'+bytes(32768)+b'm4'+bytes(32768)).hexdigest()
                    prev=[z]*3
                assert block['begin']==prev;stamp=prev[0]
                for r,h in zip(block['records'],history[end-24:end],strict=True):
                    assert r['step']==h['step'] and r['rows']==h['rows'] and r['before']==stamp!=r['after']
                    stamp=r['after'];assert abs(math.hypot(*r['grads'])-r['norm'])<=1e-5
                    assert all(math.isfinite(x) and x>=0 for x in r['sizes']+r['grads'])
                    loss=0
                    for i,(v,(_,q,y,z)) in enumerate(zip(r['scores'],r['rows'],strict=True)):
                        a=v[1];best(a);probs=[math.exp(x-max(a)) for x in a]
                        p=(sum(b for j,b in enumerate(probs) if j!=y) if i==1 else probs[z])/sum(probs)
                        loss-=math.log(p)/3
                    d=r['detail'];errors.extend([abs(d['task']-loss),abs(r['loss']-loss-.1*d['source']-.15*sum(d['reconstruct']))])
                prev=block['finish'];assert stamp==prev[0]
            for label,folder in ((arm,root),(arm+'Off',REF/'results')):
                src={};cases={};methods[label]=cases
                for c in (34,35):
                    trace=load(folder/f'{seed}-{arm}-c{c}/trace.json.gz')
                    if label==arm:
                        assert trace['projection']==prev[0] and trace['gate']==check['gate']
                        base=load(REF/f'results/{seed}-{arm}-c{c}/trace.json.gz')
                        for b,r in zip(trace['batches'],base['batches'],strict=True):
                            for x,y in zip(b['rows'],r['rows'],strict=True):
                                assert x['disabled']==y['after']
                                assert all(x[k]==y[k] for k in ('initial','updated','frozen','prediction','question','queries','receipt'))
                                assert all(best(z)==i%4 for i,z in enumerate(x['frozen'][3:]))
                    src[c],cases[str(c)]=table(folder,seed,arm,c,check)
                for c in (34,35):
                    detail,pairs[label,c]=recount(c,src,seen)
                    cases[str(c)].update(detail)
                both[label]=len(pairs[label,34]&pairs[label,35])
        for c in (34,35):
            v=methods['cue'][str(c)];h=v['held'];a=pairs['cue',c];j=len(a);comp={}
            for name in ('constant','cueOff'):
                b=pairs[name,c];comp[name]=dict(added=len(a-b),lost=len(b-a),net=len(a)-len(b))
            ok=dict(transfer=j>=24,compared=all(j>=len(pairs[k,c])+5 for k in comp),noWrite=j>=5,
                    wrong=h['wrong']<=j-5,mismatch=h['mismatch']<=3*j-15,net=h['repeat']+15<=h['related'],
                    same=h['same']+v['trained']['same']>=39,both=both['cue']>=12,retention=v['damage']<=51)
            passed=passed and all(ok.values());v.update(comparisons=comp,gates=ok)
        results[str(seed)]=dict(methods=methods,both=both)
    assert len(derivatives)==32 and len(errors)==768 and max(errors)<1e-4
    equal(dict(results=results,passed=passed),json.loads(json.dumps(score,allow_nan=False)))
    return max(derivatives),max(errors)


def audit(root):
    for name,digest in load(HERE/'results/sources.json').items():
        p=HERE.parents[1]/name
        if name.startswith('core/') and not p.is_file():p=HERE.parents[1]/'github_core'/name
        assert hashlib.sha256(normal(p)).hexdigest()==digest,name
    record=load(HERE/'results/records.json');assert len(record)==28
    for name,digest in record.items():assert hashlib.sha256(normal(root/name)).hexdigest()==digest,name
    data=load(HERE/'results/score.json')
    print('Verified 32 derivatives, 384 updates, 512 new writes and matched controls.',verify(root,data),'passed',data['passed'])


def normal(p):
    raw=p.read_bytes()
    return raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
