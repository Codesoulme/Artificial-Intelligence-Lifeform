"""Child entry point. No imports from the experiment or access to the generator."""
import json
import re
import sys
import numpy as np


def select(sentence,weights,vocab):
    groups = [[],[],[]]
    coarse = []
    spans = []
    prev = 0
    for match in re.finditer(r'「([^」]+)」([馆灯盘])',sentence):
        key,kind = match.groups()
        coarse.extend(sentence[prev:match.start()])
        spans.append(('馆灯盘'.index(kind),key,len(coarse)))
        coarse.extend(('□',kind))
        prev = match.end()
    coarse.extend(sentence[prev:])
    for j,key,where in spans:
        tokens = []
        for side,direction,n in (('-',-1,6),('+',1,4)):
            last = None
            for distance in range(1,n+1):
                pos = where+direction*distance
                if not 0<=pos<len(coarse) or coarse[pos] in '□。，':
                    break
                c = coarse[pos]
                tokens.append(side+c)
                if last is not None:
                    tokens.append(side+(c+last if direction<0 else last+c))
                last = c
        ids = [vocab.get(token,0) for token in tokens]
        ids.extend([0]*(18-len(ids)))
        groups[j].append((key,weights[:,ids].sum(1)))
    assert list(map(len,groups))==[2,2,3]
    return [max(groups[j],key=lambda item:item[1][role])[0] for role,j in enumerate((0,1,2,2))]


def indices(tables,selected,writing):
    slots = []
    for j,key in zip((0,1,2,2),selected):
        names = tables[j]
        if writing and key not in names and len(names)<4:
            names.append(key)
        slots.append(names.index(key) if key in names else -1)
    return slots


def update(matrix,keys,slots,obs,y):
    ok = (slots>=0).all(1)
    room,lamp,off,on = np.maximum(slots,0).T
    loc = room[:,None]*8+np.column_stack([off,on,4+lamp])
    k = keys[loc]*ok[:,None,None]
    raw = k@matrix
    p = np.exp(raw-raw.max(2,keepdims=True))
    p = .98*(p/p.sum(2,keepdims=True))+.005
    hit = obs[:,:4]==y[:,None]
    bit = obs[:,4:]
    a = (p[:,0]*hit).sum(1,keepdims=True)
    b = (p[:,1]*hit).sum(1,keepdims=True)
    g = (p[:,2]*bit).sum(1,keepdims=True)
    masses = np.stack([(1-g)*hit+g*b,(1-g)*a+g*hit,(1-bit)*a+bit*b],1)
    dz = .7*np.log(.05+masses)+(np.log(p)-raw)
    matrix += k.transpose(0,2,1)@(dz-dz.mean(2,keepdims=True))


def run(request):
    writing = request['mode']=='teach'
    assert writing or request['mode']=='read'
    allowed = {'mode','public','state','questions','observations'}
    assert set(request)==(allowed|{'feedback'} if writing else allowed)
    model = request['public']
    assert set(model)=={'tokens','weights','bank'}
    weights = np.array(model['weights'])
    vocab = {key:i+1 for i,key in enumerate(model['tokens'])}
    bank = np.array(model['bank'])
    state = request['state']
    if state is None:
        assert writing
        tables = [[[],[],[]] for _ in range(16)]
        matrix = np.zeros((16,32,4))
    else:
        assert set(state)=={'names','matrix'}
        tables = state['names']
        matrix = np.array(state['matrix'])
        assert matrix.shape==(16,32,4) and len(tables)==16
    if not writing:
        addresses = (bank@matrix).argmax(2)
        outputs = []
    for t,(texts,values) in enumerate(zip(request['questions'],request['observations'],strict=True)):
        assert len(texts)==len(values)==16
        slots = np.array([indices(tables[i],select(q,weights,vocab),writing) for i,q in enumerate(texts)])
        if writing:
            update(matrix,bank,slots,np.array(values),np.array(request['feedback'][t]))
        else:
            answers = []
            for i,(room,lamp,off,on) in enumerate(slots):
                if min(room,lamp,off,on)<0:
                    answers.append(-1)
                else:
                    row = addresses[i,8*room:8*room+8]
                    bit = values[i][4+row[4+lamp]]
                    answers.append(values[i][row[on if bit else off]])
            outputs.append(answers)
    if writing:
        assert len(request['feedback'])==len(request['questions'])
        return dict(names=tables,matrix=matrix.tolist())
    return outputs


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    sys.stdout.buffer.write(json.dumps(run(json.load(sys.stdin.buffer)),ensure_ascii=False,allow_nan=False,
                                       separators=(',',':')).encode('utf8'))
