"""Score the two centered branches against matched switches. No network imports."""
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cuepool_1210'))
from evaluate import group,compare,correct,probe,read,SEEDS,schedule
STORE=HERE.parent/'projection_1212/results'
ARMS=('constant','cue')


sys.path.insert(0,str(HERE.parent/'boundary_1216'))
from boundary import collect
from inspect_response import analyze


def evaluate(root):
    results={};gates=[];stats={};isolation={};rows={};switches={};boundary={}
    for seed in SEEDS:
        seen={tuple(step[0][1]) for step in schedule(seed)};assert len(seen)==8
        methods={};counts={}
        for arm in ARMS:
            init=read(root/f'{seed}-{arm}-check/check.json')
            baseline=read(HERE.parent/f'exclusion_1203/results/{seed}-exclude-s96/train.json')
            assert baseline['finish'][0]==init['shared'] and len(baseline['old'])==16
            assert all(z.index(max(z))==j%4 for j,z in enumerate(baseline['old']))
            for c0 in (34,35):
                archive=read(root/f'{seed}-{arm}-c{c0}/trace.json.gz')
                for batch in archive['batches']:
                    for row in batch['rows']:
                        prior=row['frozen'][3:]
                        assert len(prior)==16 and all(z.index(max(z))==j%4 for j,z in enumerate(prior))
            trained=dict(shared=init['shared'],after=16,offlineDamage=0);blocks={};disabled={}
            for c in ('34','35'):
                def summary(path):
                    x=probe(path,seed,arm,int(c),trained)
                    assert x['metrics']['frozen']['joint']==0 and x['writes']==64 and x['bytes']==131072
                    return {k:x[k] for k in ('cases','damage','answerChanges','bytes','writes','maxDiff')}
                blocks[c]=summary(root);disabled[c]=summary(STORE)
                trace=read(root/f'{seed}-{arm}-c{c}/trace.json.gz')
                assert trace['projection']==init['projection'] and trace['gate']==init['gate'] and trace['projection']==read(STORE/f'{seed}-{arm}-s96/train.json')['finish'][0]
                ref=read(STORE/f'{seed}-{arm}-c{c}/trace.json.gz')
                for name,field in ((arm,'after'),(arm+'Off','disabled')):
                    key=f'{seed}-{name}-c{c}'
                    rows[key],stats[key]=analyze(trace,int(c),seed,field)
                    switches[key],boundary[key]=collect(trace,int(c),field)
                    assert stats[key]['old']==boundary[key]['plus']+boundary[key]['minus']
                for a,b in zip(trace['batches'],ref['batches'],strict=True):
                    for x,y in zip(a['rows'],b['rows'],strict=True):
                        assert all(x[k]==y[k] for k in ('question','receipt','queries','initial'))
                        assert x['disabledState']==y['updated']!=x['updated']
                        assert x['disabled']==y['after'] and x['frozen']==y['frozen'] and x['prediction']==y['prediction']
            for name,values in ((arm,blocks),(arm+'Off',disabled)):
                for c,d in (('34','35'),('35','34')):
                    v=values[c];v.update(group(v['cases'],values[d]['cases'],seen))
                counts[name]=sum(correct(a) and correct(b) and a['held'] for a,b in zip(values['34']['cases'],values['35']['cases'],strict=True))
                methods[name]=values
        for c,v in methods['cue'].items():
            v['comparisons']={name:compare(v,methods[name][c]) for name in ('constant','cueOff')}
            h=v['held'];n=h['joint'];same=h['same']+v['trained']['same']
            v['gates']=dict(transfer=n>=24,compared=all(x['net']>=5 for x in v['comparisons'].values()),
                            noWrite=n>=5,wrong=n-h['wrong']>=5,mismatch=3*(n-5)>=h['mismatch'],
                            net=h['related']-h['repeat']>=15,same=same>=39,both=counts['cue']>=12,
                            retention=v['damage']<=51)
            key=f'{seed}-cue-c{c}';a=stats[key];b=stats[f'{seed}-cueOff-c{c}']
            isolation[key]=dict(split=a['hit']>=36 and a['hit']+2>=b['hit'],same=a['same']>=39,
                                risk=a['old']<=51,reduction=a['old']+25<=b['old'])
            gates.extend(v['gates'].values())
        results[str(seed)]=dict(methods=methods,both=counts)
    structure=all(all(v.values()) for v in isolation.values())
    return dict(results=results,stats=stats,rows=rows,switches=switches,boundary=boundary,isolation=isolation,
                structure=structure,behavior=all(gates),passed=all(gates) and structure)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,nargs='?',default=HERE/'results')
    print(json.dumps(evaluate(cli.parse_args().root),sort_keys=True,allow_nan=False,indent=2))
