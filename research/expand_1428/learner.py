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
    delta = k.transpose(0,2,1)@(dz-dz.mean(2,keepdims=True))
    matrix += delta


def entropy(text,value,lane_tables,matrix,weights,vocab,bank):
    chosen = select(text,weights,vocab)
    slots = indices(lane_tables,chosen,False)
    if min(slots)<0:
        return np.log(4.)
    room,lamp,off,on = slots
    raw = bank[[room*8+off,room*8+on,room*8+4+lamp]]@matrix
    p = np.exp(raw-raw.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    pans = value[:4].astype(int)
    bit = value[4:].astype(int)
    d_off = np.bincount(pans,weights=p[0],minlength=4)
    d_on = np.bincount(pans,weights=p[1],minlength=4)
    mixed = (1-bit)[:,None]*d_off+bit[:,None]*d_on
    dist = p[2]@mixed
    return float(-(dist*np.log(dist+1e-12)).sum())


def decide(request,tables,matrix,weights,vocab,bank):
    policy = request['policy']
    assert set(policy)=={'name','seed','round'}
    texts = request['questions']
    values = np.asarray(request['observations'])
    n = len(texts)
    assert values.shape==(n,16,8) and all(len(t)==16 for t in texts)
    if policy['name']=='first':
        return [0]*16
    if policy['name']=='random':
        rng = np.random.default_rng([policy['seed'],policy['round']])
        return rng.integers(0,n,size=16).tolist()
    assert policy['name']=='entropy'
    table = np.empty((n,16))
    for k in range(n):
        for i,text in enumerate(texts[k]):
            table[k,i] = entropy(text,values[k,i],tables[i],matrix[i],weights,vocab,bank)
    return [int(np.argmax(table[:,i])) for i in range(16)]


def agrees(texts,values,feedback,tables,matrix,weights,vocab,bank):
    """Greedy read-out of the chosen names in the current state; unregistered names count as conflict."""
    addresses = (bank@matrix).argmax(2)
    out = []
    for texts_row,obs_row,fb_row in zip(texts,values,feedback,strict=True):
        assert len(texts_row)==len(obs_row)==16
        row = []
        for i,(text,obs) in enumerate(zip(texts_row,obs_row,strict=True)):
            slots = indices(tables[i],select(text,weights,vocab),False)
            if min(slots)<0:
                row.append(0)
            else:
                room,lamp,off,on = slots
                line = addresses[i,8*room:8*room+8]
                bit = obs[4+line[4+lamp]]
                pred = obs[line[on if bit else off]]
                row.append(int(int(pred)==int(fb_row[i])))
        out.append(row)
    return out


def teach(texts,values,feedback,tables,matrix,weights,vocab,bank):
    for t,(sentences,obs) in enumerate(zip(texts,values,strict=True)):
        assert len(sentences)==len(obs)==16
        obs_a = np.array(obs)
        fb = np.array(feedback[t])
        slots = []
        for i,q in enumerate(sentences):
            if int(fb[i])<0:
                slots.append([-1,-1,-1,-1])
                continue
            slots.append(indices(tables[i],select(q,weights,vocab),True))
        update(matrix,bank,np.array(slots),obs_a,fb)


def read(request,tables,matrix,weights,vocab,bank):
    values = request['observations']
    addresses = (bank@matrix).argmax(2)
    outputs = []
    for texts,obs in zip(request['questions'],values,strict=True):
        assert len(texts)==len(obs)==16
        slots = np.array([indices(tables[i],select(q,weights,vocab),False) for i,q in enumerate(texts)])
        answers = []
        for i,(room,lamp,off,on) in enumerate(slots):
            if min(room,lamp,off,on)<0:
                answers.append(-1)
            else:
                row = addresses[i,8*room:8*room+8]
                bit = obs[i][4+row[4+lamp]]
                answers.append(obs[i][row[on if bit else off]])
        outputs.append(answers)
    return outputs


def public(model):
    assert set(model)=={'tokens','weights','bank'}
    return (np.array(model['weights']),{key:i+1 for i,key in enumerate(model['tokens'])},np.array(model['bank']))


def state_of(request):
    state = request['state']
    if state is None:
        return [[[],[],[]] for _ in range(16)],np.zeros((16,32,4))
    assert set(state)=={'names','matrix'}
    tables = state['names']
    matrix = np.array(state['matrix'])
    assert matrix.shape==(16,32,4) and len(tables)==16
    return tables,matrix


def run(request):
    mode = request['mode']
    weights,vocab,bank = public(request['public'])
    if mode=='select':
        assert set(request)=={'mode','public','state','questions','observations','policy'}
        tables,matrix = state_of(request)
        return dict(picks=decide(request,tables,matrix,weights,vocab,bank))
    if mode=='agree':
        assert set(request)=={'mode','public','state','questions','observations','feedback'}
        tables,matrix = state_of(request)
        return dict(agree=agrees(request['questions'],request['observations'],request['feedback'],tables,matrix,weights,vocab,bank))
    if mode=='teach':
        assert set(request)=={'mode','public','state','questions','observations','feedback'}
        assert len(request['feedback'])==len(request['questions'])
        tables,matrix = state_of(request)
        teach(request['questions'],request['observations'],request['feedback'],tables,matrix,weights,vocab,bank)
        return dict(names=tables,matrix=matrix.tolist())
    assert mode=='read'
    assert set(request)=={'mode','public','state','questions','observations'}
    tables,matrix = state_of(request)
    return read(request,tables,matrix,weights,vocab,bank)


def dump(reply):
    return json.dumps(reply,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')


def session():
    tables = [[[],[],[]] for _ in range(16)]
    matrix = np.zeros((16,32,4))
    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        request = json.loads(line)
        mode = request['mode']
        weights,vocab,bank = public(request['public'])
        if mode=='select':
            assert set(request)=={'mode','public','questions','observations','policy'}
            reply = dict(picks=decide(request,tables,matrix,weights,vocab,bank))
        elif mode=='agree':
            assert set(request)=={'mode','public','questions','observations','feedback'}
            reply = dict(agree=agrees(request['questions'],request['observations'],request['feedback'],tables,matrix,weights,vocab,bank))
        elif mode=='teach':
            assert set(request)=={'mode','public','questions','observations','feedback'}
            assert len(request['feedback'])==len(request['questions'])
            teach(request['questions'],request['observations'],request['feedback'],tables,matrix,weights,vocab,bank)
            reply = dict(names=tables,matrix=matrix.tolist())
        else:
            assert mode=='read'
            assert set(request)=={'mode','public','state','questions','observations'}
            t,m = state_of(request)
            reply = read(request,t,m,weights,vocab,bank)
        sys.stdout.buffer.write(dump(reply)+b'\n')
        sys.stdout.buffer.flush()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    if sys.argv[1:]==['--session']:
        session()
    else:
        sys.stdout.buffer.write(dump(run(json.load(sys.stdin.buffer))))
