"""Recount T1217 from raw archived logits, without model imports."""
import sys,json,hashlib,importlib.util
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'projection_1212'
sys.path.insert(0,str(HERE.parent/'cuepool_1210'))
from audit import table,recount,load,equal,best
sys.path.insert(0,str(HERE.parent/'boundary_1216'))
sys.path.insert(0,str(HERE.parent/'selfread_1215'))


def independent(folder,read_trace):
    # Load the two earlier recount modules under distinct names.
    spec=importlib.util.spec_from_file_location('audit_'+folder,HERE.parent/folder/'recount.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn=FunctionType(module.recount.__code__,dict(vars(module),trace=read_trace))
    return module,fn()


def verify(root,score):
    results={};passed=True;derivatives=[];errors=[]
    for seed in (282000,283000):
        methods={};both={};pairs={}
        seen={(16+i,24+(i+2*(seed==283000))%4,c) for i in range(4) for c in (34,35)}
        for arm in ('constant','cue'):
            check=load(root/f'{seed}-{arm}-check/check.json')
            trained=load(REF/f'results/{seed}-{arm}-s96/train.json')
            assert check['projection']==trained['finish'][0]
            assert all(check[k]==v for k,v in trained['identity'].items())
            for c,t in zip((34,35),check['trials'],strict=True):
                step=t['step'];end=24*((step+23)//24)
                reference=load(REF/f'results/{seed}-{arm}-s{end}/train.json')['records'][(step-1)%24]
                assert t['cue']==c==t['rows'][0][1][2] and t['rows']==reference['rows']
                assert t['offGrad']==t['originalGrad'] and min(t['diffs'])>0 and len(t['errors'])==2
                errors.extend(t['errors'])
                a,b,f,z=[t[k] for k in ('active','original','future','changed')]
                assert b['keys']!=a['keys']==f['keys']==z['keys']
                assert b['state']!=a['state']==f['state']!=z['state']
                assert a['scores']==f['scores'] and a['scores']!=z['scores']
                assert a['scores'][2]==b['scores'][2]==t['native'][2]
                for u,v,w,native in zip(a['scores'],b['scores'],z['scores'],t['native'],strict=True):
                    assert u[0]==v[0]==w[0]==native[0]
                for k in ('m2','m4'):
                    g,d=t['tests'][k];assert g['norm']>=1e-8 and abs(g['target']-g['norm'])<1e-12
                    for r in (g,d):
                        lo,hi=r['samples'];err=abs((hi-lo)/2e-5-r['target'])
                        assert err==r['error']<=1e-7;derivatives.append(err)
            for label,folder in ((arm,root),(arm+'Off',REF/'results')):
                src={};cases={};methods[label]=cases
                for c in (34,35):
                    trace=load(folder/f'{seed}-{arm}-c{c}/trace.json.gz')
                    if label==arm:
                        assert trace['projection']==check['projection'] and trace['gate']==check['gate']
                        base=load(REF/f'results/{seed}-{arm}-c{c}/trace.json.gz')
                        for b,r in zip(trace['batches'],base['batches'],strict=True):
                            for x,y in zip(b['rows'],r['rows'],strict=True):
                                assert x['disabledState']==y['updated']!=x['updated']
                                assert x['disabled']==y['after']
                                assert all(x[k]==y[k] for k in ('initial','frozen','prediction','question','queries','receipt'))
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
    assert len(derivatives)==32 and len(errors)==16 and max(errors)<=1e-5
    def read_trace(key):return load(root/key/'trace.json.gz')
    model,(rows,summary)=independent('selfread_1215',read_trace)
    _,(switches,changes)=independent('boundary_1216',read_trace)
    old=load(HERE.parent/'selfread_1215/results/summary.json')
    gates={}
    for k,v in summary['stats'].items():
        s,m,c=k.split('-');q=results[s]['methods'][m][c[1:]]
        assert v['actual']==q['held']['joint']
        detail=changes['stats'][k]
        assert all(sum(g[x] for g in detail['groups'].values())==n for x,n in [('trigger',v['old']),('damage',q['damage'])])
        if m.endswith('Off'):
            assert v==old['stats'][k]
        if m=='cue':
            ref=summary['stats'][k.replace('cue','cueOff')]
            gates[k]=dict(split=v['hit']>=max(36,ref['hit']-2),same=v['same']>=39,
                          risk=v['old']<=51,reduction=ref['old']-v['old']>=25)
    equal(results,json.loads(json.dumps(score['results'],allow_nan=False)))
    model.match(rows,score['rows'])
    assert summary['stats']==score['stats'] and switches==score['switches'] and changes['stats']==score['boundary']
    assert gates==score['isolation']
    structure=all(all(v.values()) for v in gates.values())
    assert structure==score['structure'] and passed==score['behavior'] and (passed and structure)==score['passed']
    return max(derivatives),max(errors)


def audit(root):
    for name,digest in load(HERE/'results/sources.json').items():
        p=HERE.parents[1]/name
        if name.startswith('core/') and not p.is_file():p=HERE.parents[1]/'github_core'/name
        assert hashlib.sha256(normal(p)).hexdigest()==digest,name
    record=load(HERE/'results/records.json');assert len(record)==12
    for name,digest in record.items():assert hashlib.sha256(normal(root/name)).hexdigest()==digest,name
    data=load(HERE/'results/score.json')
    print('Verified 32 derivatives, 16 address errors, 512 writes and 768 matched comparisons.',verify(root,data),'passed',data['passed'])


def normal(p):
    raw=p.read_bytes()
    return raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
