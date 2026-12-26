"""Recount T1211 from exact target intervals with bit sets, without an event sweep."""
from pathlib import Path
import json,sys
from fractions import Fraction
import hashlib
from gain import archive,brute,stop


def verify(folder):
    load=lambda k:json.loads((folder/(k+'.json')).read_bytes())
    doc=load('summary');segments=load('segments');items=load('intervals');src,hashes,score=archive()
    assert hashes==load('inputs') and len(items)==4736
    grid=sorted({Fraction(0),Fraction(1)}|{Fraction(x) for *_,v in items if v for x in [v[0],v[2]] if x is not None})
    loc={x:2*i for i,x in enumerate(grid)};size=len(grid)*2;full=(1<<size)-1
    assert len(segments)==size==doc['segments']
    assert [v[:2] for v in segments]==[[str(x),z] for x in grid for z in (0,1)]
    groups=[(s,c) for s in (282000,283000) for c in (34,35)]
    assert list(map(tuple,doc['groups']))==groups
    records={(s,c,tag,tuple(k)):(y,v) for s,c,tag,k,y,v in items};assert len(records)==len(items)
    def bits(s,c,tag,k,y,u,v):
        label,x=records.pop((s,c,tag,k));assert label==y
        events=brute(u,v,y)
        if not events:assert x is None;return 0
        assert events[0][2]==1 and len(events) in (1,2)
        a=events[0];b=events[1] if len(events)==2 else None
        assert x==[str(a[0]),not a[1],str(b[0]) if b else None,bool(b and b[1])]
        low=loc[a[0]]+a[1];high=size if b is None else loc[b[0]]+b[1]
        assert 0<=low<high<=size
        return (1<<high)-(1<<low)
    def totals(masks):
        # Parallel binary counters. Each bit position represents one point or open interval.
        digits=[]
        for x in masks:
            i=0
            while x:
                if i==len(digits):digits.append(0)
                digits[i],x=digits[i]^x,digits[i]&x;i+=1
        return [sum(((z>>j)&1)<<i for i,z in enumerate(digits)) for j in range(size)]
    pairs={};minima=[48]*size;valid=[True]*size
    for idx,(s,c) in enumerate(groups):
        same=[];loss=[];yes={};no={}
        for row in src[s,c]:
            stop();q=row['question'];r=row['receipt']
            for i,(u,a,b) in enumerate(zip(row['queries'],row['frozen'],row['after'],strict=True)):
                key=(*u[:2],r)
                if u[2]==32:
                    j=(u[0]-16)*4+u[1]-24;assert j==i-3
                    loss.append(full^bits(s,c,'old',(*q[:2],r,j),j%4,a,b))
                elif u==q:same.append(bits(s,c,'same',key,r,a,b))
                elif (u[1]-u[0])%4!=(0 if s==282000 else 2):
                    use=i==(2 if c==34 else 1);d=yes if use else no;assert key not in d
                    d[key]=bits(s,c,'related' if use else 'other',key,r,a,b)
        assert len(same)==64 and len(loss)==1024 and yes.keys()==no.keys() and len(yes)==48
        w=pairs[s,c]={k:yes[k]&~no[k] for k in yes};assert sorted(k for k,v in w.items() if v)==list(map(tuple,doc['ever'][idx]))
        cols=[totals(masks) for masks in [w.values(),yes.values(),no.values(),same,loss]]
        assert list(zip(*cols))==[tuple(p[2][idx]) for p in segments]
        test=[];net=[];safe=[]
        for j,(n,r,u,m,d) in enumerate(zip(*cols)):
            minima[j]=min(n,minima[j]);net.append(r-u)
            if d<=51:safe.append(n)
            test.append(n>=24 and r>=u+15 and m>=39 and d<=51);valid[j]&=test[-1]
        assert doc['possible'][idx]==any(test) and doc['peaks'][idx]==[max(cols[0]),max(net),max(cols[3]),max(safe)]
    assert not records and doc['jointMax']==max(minima)
    for i,s in enumerate((282000,283000)):
        twos=totals(v & pairs[s,35][k] for k,v in pairs[s,34].items())
        assert twos==[v[3][i] for v in segments] and max(twos)==doc['bothMax'][i]
        valid=[t and v>=12 for t,v in zip(valid,twos)]
    assert doc['feasible']==[i for i,ok in enumerate(valid) if ok]
    assert doc['anchors']=={str(k):segments[loc[k]][2:] for k in (0,1)} and doc['tail']==segments[-1][2:]
    print('Independent recount OK',size,'cells,',len(items),'intervals,',sum(valid),'feasible')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==3:
        d,src=map(Path,sys.argv[1:]);verify(src);stop();d.mkdir(parents=True,exist_ok=False)
        checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob('*.json')}
        (d/'checked.json').write_bytes((json.dumps(checks,sort_keys=True)+'\n').encode())
    else:verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results')
