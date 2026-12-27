from pathlib import Path
import json,gzip,hashlib,sys
root=Path(__file__).resolve().parent.parent/'blend_1261/results'
p=root/'decisions.json.gz'
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((root/'records.json').read_bytes())[p.name]
r=json.loads(gzip.decompress(p.read_bytes()))
blocks=set()
found=[]
for key,event in r.items():
    tag,seed,cue,n,step=key.split('-')
    if not 2<=int(step)<=6:
        continue
    left=r[key[:-1]+str(int(step)-1)]['arms']['equal']['pred']
    right=event['arms']['equal']['pred']
    if any(a is not None and a!=b for a,b in zip(left,right,strict=True)):
        blocks.add((tag,int(seed),int(cue),8*(int(n)//8)))
        found.append(key)
assert blocks=={('aa',283000,34,8),('aa',283000,35,8),('ba',283000,35,0)}
out=Path(sys.argv[1])
out.mkdir()
(out/'selection.json').write_text(json.dumps(sorted(found)))
print('First teaching changes',sorted(found))
