"""Exact offline feasibility test on the four archived T1210b cue traces."""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import argparse, gzip, hashlib, json, math

HERE=Path(__file__).resolve().parent
REF=HERE.parent/'cuepool_1210/results'
SEEDS=(282000,283000)
GROUPS=[(s,c) for s in SEEDS for c in (34,35)]
ZERO=F(0)


def stop():
    if any((d/'STOP').exists() for d in (HERE,HERE/'evidence',HERE.parent,REF,REF.parent,HERE.parents[1],Path.cwd())):
        raise SystemExit('STOP')


def archive():
    files=json.loads((REF/'records.json').read_bytes());src={};hashes={}
    for s,c in GROUPS:
        stop();name=f'{s}-cue-c{c}/trace.json.gz';buf=(REF/name).read_bytes()
        hashes[name]=hashlib.sha256(buf).hexdigest();assert hashes[name]==files[name]
        v=json.loads(gzip.decompress(buf));assert (v['seed'],v['cue'],v['method'])==(s,c,'cue')
        src[s,c]=[r for b in v['batches'] for r in b['rows']];assert len(src[s,c])==64
    return src,hashes,json.loads((REF/'score.json').read_bytes())['results']


def win_interval(before,after,y):
    """Intersect three half-lines. At a tie the lower index wins."""
    lo,lc,hi,hc=ZERO,True,None,False
    for i in range(4):
        if i==y:continue
        b=F(before[y])-F(before[i]);d=F(after[y])-F(after[i])-b;tie=y<i
        if not d:
            if b<0 or (not b and not tie):return None
            continue
        x=-b/d
        if d>0:
            if x>lo:lo,lc=x,tie
            elif x==lo:lc=lc and tie
        elif hi is None or x<hi:hi,hc=x,tie
        elif x==hi:hc=hc and tie
    if hi is not None and (lo>hi or (lo==hi and not (lc and hc))):return None
    return lo,lc,hi,hc


def transitions(interval):
    if interval is None:return []
    a,left,b,right=interval
    return [(a,int(not left),1)]+([] if b is None else [(b,int(right),-1)])


def brute(before,after,y):
    """Independent event construction. Integer arithmetic on the original binary scores."""
    ratios=[v.as_integer_ratio() for v in before+after];m=max(d for _,d in ratios)
    v=[a*(m//b) for a,b in ratios];b=v[:4];d=[x-z for x,z in zip(v[4:],b)]
    roots={ZERO}
    for i in range(4):
        for j in range(i):
            if d[i]!=d[j]:
                x=F(b[j]-b[i],d[i]-d[j])
                if x>=0:roots.add(x)
    xs=sorted(roots);out=[];prior=0
    for x,z in zip(xs,xs[1:]+[xs[-1]+2]):
        for side,g in enumerate((x,(x+z)/2)):
            scores=[q*g.denominator+r*g.numerator for q,r in zip(b,d)]
            won=int(scores.index(max(scores))==y)
            if won!=prior:out.append((x,side,won-prior))
            prior=won
    return out


def trials():
    for b,a,y,want in [([0,1,0,0],[0,1,0,0],0,[]),([0]*4,[0]*4,0,[(0,0,1)]),
                       ([1,0,-1,-3],[0,0,0,-3],1,[]),([-1,0,1,-3],[0,0,0,-3],0,[(1,0,1)]),
                       ([0,1,-1,-3],[0,0,0,-3],0,[(1,0,1),(1,1,-1)]),
                       ([0,0,-1,-3],[0,1,0,-3],1,[(0,1,1)]),([0,0,0,0],[0,1,2,3],0,[(0,0,1),(0,1,-1)])]:
        assert transitions(win_interval(b,a,y))==brute(b,a,y)==want,(b,a,y,want)


def collect(src,score):
    changes=defaultdict(list);rows=[];items=set()
    for (s,c),examples in src.items():
        block=score[str(s)]['methods']['cue']['cues'][str(c)]
        held={tuple(r['query']) for r in block['cases'] if r['held']};assert len(held)==12
        for row in examples:
            stop();q=row['question'];r=row['receipt'];assert q[2]==c
            assert len(row['queries'])==19
            for j,(u,b,a) in enumerate(zip(row['queries'],row['frozen'],row['after'],strict=True)):
                assert len(a)==len(b)==4 and all(map(math.isfinite,b+a))
                key=(*u[:2],r);y=r
                if j==0:tag='same';assert u==q
                elif j<3:
                    if tuple(u) not in held:continue
                    tag='related' if u[c-34]==q[c-34] else 'other'
                    assert (tag=='related')==(j==36-c)
                else:
                    tag='old';key=(*q[:2],r,j-3);y=(j-3)%4
                    assert u==[16+(j-3)//4,24+y,32] and b.index(max(b))==y
                item=(s,c,tag,key);assert item not in items;items.add(item)
                z=win_interval(b,a,y);ev=transitions(z);assert ev==brute(b,a,y),item
                for x,side,delta in ev:changes[x,side].append((*item,delta))
                rows.append([s,c,tag,key,y,None if z is None else [str(z[0]),z[1],None if z[2] is None else str(z[2]),z[3]]])
    assert len(items)==4*(64+96+1024)
    return changes,rows


def scan(changes,score):
    # Only boundaries changing a target winner can affect any required count.
    answers={(s,c):{k:set() for k in ('related','other','same','old')} for s,c in GROUPS}
    ever={g:set() for g in GROUPS};segments=[];eligible=[];peaks={g:[0,0,0,0] for g in GROUPS}
    anchors={};both_max=[0,0];joint_max=0;possible=[False]*4
    xs=sorted({x for x,_ in changes}|{ZERO,F(1)})
    for i,x in enumerate(xs):
        if i%128==0:stop()
        for side in (0,1):
            for s,c,k,key,delta in changes.get((x,side),[]):
                pool=answers[s,c][k]
                if delta==1:assert key not in pool;pool.add(key)
                else:pool.remove(key)
            counts=[];wins={};ok=[]
            for j,g in enumerate(GROUPS):
                d=answers[g];r=d['related'];u=d['other'];w=r-u;wins[g]=w;ever[g].update(w)
                n=len(w);net=len(r)-len(u);same=len(d['same']);loss=1024-len(d['old'])
                good=n>=24 and net>=15 and same>=39 and loss<=51
                possible[j]|=good;ok.append(good)
                peaks[g]=list(map(max,peaks[g],[n,net,same,n if loss<=51 else 0]))
                counts.append([n,len(r),len(u),same,loss])
            both=[len(wins[s,34]&wins[s,35]) for s in SEEDS];both_max=list(map(max,both_max,both))
            joint_max=max(joint_max,min(v[0] for v in counts))
            point=[str(x),side,counts,both];segments.append(point)
            if all(ok) and min(both)>=12:eligible.append(len(segments)-1)
            if not side and x in (0,1):anchors[str(x)]=point[2:]
    for i,(s,c) in enumerate(GROUPS):
        d=score[str(s)]['methods']['cue'];b=d['cues'][str(c)];h=b['held']
        assert anchors['1'][0][i]==[h['joint'],h['related'],h['repeat'],h['same']+b['trained']['same'],b['damage']]
        assert anchors['1'][1][i//2]==d['both'] and anchors['0'][0][i]==[0,12,12,16,0]
    summary=dict(groups=GROUPS,anchors=anchors,tail=segments[-1][2:],possible=possible,
                 peaks=[peaks[g] for g in GROUPS],ever=[sorted(ever[g]) for g in GROUPS],
                 jointMax=joint_max,bothMax=both_max,feasible=eligible,segments=len(segments))
    return segments,summary


def run():
    trials();data,inputs,score=archive();events,rows=collect(data,score);segments,summary=scan(events,score)
    return dict(inputs=inputs,intervals=rows,segments=segments,summary=summary)


def encode(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('dest',type=Path,nargs='?');args=cli.parse_args()
    data=run();stop()
    if args.dest:
        args.dest.mkdir(parents=True,exist_ok=False)
        for k,v in data.items():(args.dest/(k+'.json')).write_bytes(encode(v))
    else:
        for k,v in data.items():assert encode(v)==(HERE/'results'/(k+'.json')).read_bytes().replace(b'\r\n',b'\n')
    print('verified',len(data['intervals']),len(data['segments']))
