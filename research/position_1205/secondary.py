"""Secondary analysis. No selection of permutations or model answers."""
import argparse,json
from analyze import STORE,ORDERS,analyze


def secondary(report):
    output={}
    for method in ('full','exclude'):
        group=[v for k,v in report.items() if '-'+method+'-' in k]
        assert len(group)==4
        results={}
        for order in ORDERS:
            comparisons=[]
            for batch in group:
                base=batch['orders']['ABC']['cases'];chosen=batch['orders'][order]['cases']
                for a,b in zip(base,chosen,strict=True):
                    assert all(a[k]==b[k] for k in ('held','query','receipt','supports'))
                    if a['held']:comparisons.append((a,b))
            assert len(comparisons)==192
            def diff(first,last):return sum(a[first]!=b[last] for a,b in comparisons)
            results[order]=dict(changedSupport=diff('canonical','canonical'),changedBoth=diff('canonical','matched'),
                changedQuestion=sum(b['canonical']!=b['matched'] for a,b in comparisons),
                changedPrior=diff('offCanonical','offMatched'),
                adopted=sum(b['canonical'][0]==b['receipt'] for a,b in comparisons),
                copied=sum(b['canonical'][1]==b['receipt'] for a,b in comparisons),
                matchedAdopted=sum(b['matched'][0]==b['receipt'] for a,b in comparisons),
                matchedCopied=sum(b['matched'][1]==b['receipt'] for a,b in comparisons))
        probes=[(tag[-1],v) for batch in group for tag,v in batch['criteria'].items()]
        passed=[(a,v) for a,v in probes if v['keyPass'] and v['writtenPass']]
        wins={metric:sum(v[a][metric]>v['A' if a=='B' else 'B'][metric] for a,v in passed) for metric in ('key','written')}
        output[method]=dict(orders=results,passed=len(passed),betterThanOtherTail=wins)
    return output


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=type(STORE),default=STORE,nargs='?')
    print(json.dumps(secondary(analyze(p.parse_args().root)),indent=2))
