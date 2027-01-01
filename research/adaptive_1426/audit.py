"""Recount parsing, entropy choices, 96-slot damage, agreement checks, adaptive re-queries and paired answers."""
from pathlib import Path
import sys
import re
import numpy as np
from train import (ROOT,read,digest,SEEDS,RULES,CONDITIONS,MAPS,CHECKS,POLICY_SEED,INSTANCES,DAMAGED,SLOTS,
                   candidates,questions,labels,answers,scenario,ROUNDS,CHOICES)
from textkeys_1414.train import LEX
from learnupdate_1395.audit import data as lesson_data

KINDS = (0,1,2,2)
MARGIN = 1.e-9


def stated_roles(text,letters):
    place = re.findall(r'(?:^去|。去|改用|换成)(.)馆',text)
    light = re.findall(r'(?:看|只认|以)(.)灯',text)
    match = re.findall(r'(没?)(亮|灭)(时读|就查|时去读)(.)盘',text)
    assert len(place)==len(light)==1 and len(match)==2
    by_bit = {int((phase=='亮')!=bool(neg)):letters[2].index(symbol) for neg,phase,_,symbol in match}
    return [letters[0].index(place[0]),letters[1].index(light[0]),by_bit[0],by_bit[1]]


def independent(texts,roles,lookup):
    letters = LEX[1]
    exact = {w:j+1 for j,w in enumerate(lookup)}
    pooled = {w:j+1 for j,w in enumerate(sorted(set(k[0]+k[2:] for k in lookup)))}
    indices = np.zeros((2,len(texts),7,18),dtype=int)
    labels = []
    for i,text in enumerate(texts):
        assert stated_roles(text,letters)==roles[i].tolist()
        slots = [j for group in letters for j,c in enumerate(text) if c in group]
        assert len(set(slots))==len(slots)==7
        labels.append([group.index(c) for group in letters for c in text if c in group])
        for j,pos in enumerate(slots):
            entries = []
            for dx,n,side in [(-1,6,'-'),(1,4,'+')]:
                for distance in range(1,n+1):
                    at = pos+dx*distance
                    if at<0 or at>=len(text) or at in slots or text[at] in '，。':
                        break
                    entries.append((side,distance-1,text[at]))
                    if distance>1:
                        start = min(at,at-dx)
                        entries.append((side,distance-1,text[start:start+2]))
            indices[0,i,j,:len(entries)] = [exact.get(s+str(k)+c,0) for s,k,c in entries]
            indices[1,i,j,:len(entries)] = [pooled.get(s+c,0) for s,_,c in entries]
    return np.asarray(labels),indices


def scores_for(matrix,x):
    return [np.take(matrix[j],x[:,a:b]).sum(axis=-1)
            for j,(a,b) in enumerate(((0,2),(2,4),(4,7),(4,7)))]


def decode(texts,roles,code,condition,model):
    masked,words,expected = [],[],[]
    for n,text in enumerate(texts):
        groups = [[],[],[]]
        segments = text.split('「')
        result = segments[0]
        for segment in segments[1:]:
            key,tail = segment.split('」')
            j = '馆灯盘'.index(tail[0])
            result += LEX[1][j][len(groups[j])]+tail
            groups[j].append(key)
        assert list(map(len,groups))==[2,2,3]
        t,i = divmod(n,16)
        correct = [code[i][j][k] for j,k in zip(KINDS,roles[t,i])]
        expected.append([groups[j].index(key) for j,key in zip(KINDS,correct)])
        for j,group in enumerate(groups):
            assert len(set(group))==len(group)
            allowed = code[i][j][:4] if condition=='clean' else code[i][j][4:8]
            distractor, = [v for v in group if v not in correct]
            assert distractor in allowed
        masked.append(result)
        words.append(groups)
    _,ids = independent(masked,np.array(expected),model['lookup'])
    logits = scores_for(np.asarray(model['shared']['weights']),ids[1])
    pick = np.stack([val.argmax(1) for val in logits],1)
    names = np.empty((len(texts),4),dtype=object)
    for n in range(len(texts)):
        names[n] = [words[n][j][pick[n,role]] for role,j in enumerate(KINDS)]
    return names


def answer(table,slots,values):
    origin = slots[:,:,0]
    relevant = table[np.arange(16)[None,:],origin]
    addresses = relevant.copy()
    addresses[:,:,4:] += 4
    physical = np.take_along_axis(values,addresses,2)
    idx = np.stack((4+slots[:,:,1],slots[:,:,2],slots[:,:,3]),2)
    which,a,b = np.take_along_axis(physical,idx,2).transpose(2,0,1)
    return np.where(which,b,a)


def step(matrix,keys,room,lamp,off,on,obs,y):
    if min(room,lamp,off,on)<0:
        return
    k = keys[[room*8+off,room*8+on,room*8+4+lamp]]
    raw = k@matrix
    p = np.exp(raw-raw.max(1,keepdims=True))
    p = .98*(p/p.sum(1,keepdims=True))+.005
    hit = (obs[:4]==y).astype(float)
    bit = obs[4:].astype(float)
    a = (p[0]*hit).sum()
    b = (p[1]*hit).sum()
    g = (p[2]*bit).sum()
    masses = np.stack([(1-g)*hit+g*b,(1-g)*a+g*hit,(1-bit)*a+bit*b])
    dz = .7*np.log(.05+masses)+(np.log(p)-raw)
    matrix += k.T@(dz-dz.mean(1,keepdims=True))


def entropy4(names,lane_tables,matrix,keys,obs):
    slots = [lane_tables[j].index(names[role]) if names[role] in lane_tables[j] else -1
             for role,j in enumerate(KINDS)]
    if min(slots)<0:
        return np.log(4.)
    room,lamp,off,on = slots
    def soft(loc):
        raw = keys[loc]@matrix
        e = np.exp(raw-raw.max())
        return e/e.sum()
    po,pn,pl = soft(room*8+off),soft(room*8+on),soft(room*8+4+lamp)
    v = obs[:4].astype(int)
    bit = obs[4:].astype(int)
    d_off = np.zeros(4)
    d_on = np.zeros(4)
    for a in range(4):
        d_off[v[a]] += po[a]
        d_on[v[a]] += pn[a]
    dist = np.zeros(4)
    for al in range(4):
        dist += pl[al]*((1-bit[al])*d_off+bit[al]*d_on)
    return float(-(dist*np.log(dist+1e-12)).sum())


def agrees(names,lane_tables,matrix,keys,obs,fb):
    slots = [lane_tables[j].index(names[role]) if names[role] in lane_tables[j] else -1
             for role,j in enumerate(KINDS)]
    if min(slots)<0:
        return 0
    room,lamp,off,on = slots
    addresses = (keys@matrix).argmax(1)
    row = addresses[8*room:8*room+8]
    bit = obs[4+row[4+lamp]]
    pred = obs[row[on if bit else off]]
    return int(int(pred)==int(fb))


def audit(root=ROOT/'results'):
    assert digest(ROOT.parent/'stateonly_1420/results/fit.json')==read(ROOT.parent/'stateonly_1420/results/records.json')['fit.json']
    fit = read(root/'fit.json')
    original = read(ROOT.parent/'nametable_1419/results/fit.json')
    expected,groups,checks = {},{},{}
    worst = 0.
    for seed in SEEDS:
        model = original['models'][str(seed)]
        keys = np.array(original['bank'][str(seed)])
        vocab = sorted(set(item[0]+item[2:] for item in model['lookup']))
        assert fit['models'][str(seed)]==dict(tokens=vocab,weights=model['shared']['weights'],
                                             bank=original['bank'][str(seed)])
        rng = np.random.default_rng(36820000+seed)
        for _ in range(16):
            rng.permutation(32)
        cases = [lesson_data(36830000+100*j+seed,4) for j in range(4)]
        truth = np.stack([case[0]%4 for case in cases],1)
        lessons = []
        for t in range(24):
            for op in range(4):
                for j,(_,x,l,r,_,y) in enumerate(cases):
                    lessons.append(np.array([[j,op,ll,rr] for ll,rr in zip(l[:,t,op],r[:,t,op])]))
        test = rng.integers(0,4,(32,16,4))
        test[:,:,3] = (test[:,:,2]+rng.integers(1,4,(32,16)))%4
        roles = np.concatenate((np.stack(lessons),test))
        q = rng.integers(0,4,(32,16,8))
        q[:,:,4:] &= 1
        alternate = q.copy()
        for t,line in enumerate(test):
            for i,(j,k,_,_) in enumerate(line):
                alternate[t,i,4+truth[i,j,4+k]] ^= 1
        queries = np.concatenate((q,alternate))
        targets = answer(truth,np.concatenate((test,test)),queries)
        code = labels(seed+500000)
        _,truth2,roles2,_,_,queries2 = scenario(seed)
        assert np.array_equal(truth,truth2) and np.array_equal(roles,roles2) and np.array_equal(queries,queries2)
        roles_c,obs_c = candidates(seed)
        flat = roles_c.reshape(-1,16,4)
        assert all(roles_c[r,k,i,0]==roles_c[r,k,0,0] and roles_c[r,k,i,1]==roles_c[r,k,0,1]
                   for r in range(ROUNDS) for k in range(CHOICES) for i in range(16))
        raw_c = questions(seed+14460000,flat,code,'extra')
        assert len(raw_c)==ROUNDS*CHOICES*16
        cand_names = decode(raw_c,flat,code,'extra',model)
        y_c = answers(truth,flat,obs_c.reshape(-1,16,8)).reshape(ROUNDS,CHOICES,16)
        channels = {}
        for condition in CONDITIONS:
            damaged = DAMAGED[condition]
            for index in range(1 if condition=='clean' else MAPS):
                hit = np.zeros((SLOTS,16),dtype=bool)
                delta = np.zeros((SLOTS,16),dtype=int)
                if damaged:
                    drng = np.random.default_rng(14830000+seed*1000+damaged*100+index)
                    for i in range(16):
                        slots = drng.choice(SLOTS,size=damaged,replace=False)
                        shifts = drng.integers(1,4,size=damaged)
                        for n,s in zip(slots,shifts):
                            hit[n,i] = True
                            delta[n,i] = s
                    assert (hit.sum(0)==damaged).all()
                channels[(condition,index)] = (hit,delta)
        raw_t = questions(seed+500000,roles,code,'extra')
        assert len(raw_t)==448*16
        test_names = decode(raw_t[384*16:416*16],roles[384:],code,'extra',model)
        for condition in CONDITIONS:
            for index in range(1 if condition=='clean' else MAPS):
                hit,delta = channels[(condition,index)]
                for rule in RULES:
                    doc = read(root/f'{seed}-{condition}-{index}-{rule}.json.gz')
                    assert doc['seed']==seed and doc['rule']==rule and doc['condition']==condition and doc['index']==index
                    assert doc['checks']==list(CHECKS) and doc['rounds']==ROUNDS and doc['choices']==CHOICES
                    applied = doc['applied']
                    recorded_fb = doc['slot_feedback']
                    recorded_agree = doc['agree']
                    recorded_consumed = doc['consumed']
                    assert len(applied)==ROUNDS and len(doc['picks'])==ROUNDS and all(len(row)==16 for row in doc['picks'])
                    assert len(recorded_fb)==ROUNDS and len(recorded_agree)==ROUNDS and len(recorded_consumed)==ROUNDS
                    tables = [[[],[],[]] for _ in range(16)]
                    matrix = np.zeros((16,32,4))
                    for r in range(ROUNDS):
                        for i in range(16):
                            ent = np.array([entropy4(cand_names[((r*CHOICES+k)*16)+i],tables[i],matrix[i],keys,obs_c[r,k,i])
                                            for k in range(CHOICES)])
                            assert ent[doc['picks'][r][i]]>=ent.max()-MARGIN,(seed,condition,index,rule,r,i)
                        round_used = 0
                        for i in range(16):
                            k = doc['picks'][r][i]
                            y = int(y_c[r,k,i])
                            obs = obs_c[r,k,i]
                            v0 = (y+int(delta[3*r,i]))%4 if hit[3*r,i] else y
                            if rule=='single':
                                values = [v0,-1,-1]
                                use = v0
                                assert recorded_agree[r][i]==-1
                                round_used += 1
                            elif rule=='triple':
                                values = [(y+int(delta[3*r+j,i]))%4 if hit[3*r+j,i] else y for j in range(3)]
                                counts = [values.count(x) for x in values]
                                use = values[counts.index(max(counts))] if max(counts)>=2 else -1
                                assert recorded_agree[r][i]==-1
                                round_used += 3
                            else:
                                chosen = cand_names[(r*CHOICES+k)*16+i]
                                a = agrees(chosen,tables[i],matrix[i],keys,obs,v0)
                                assert recorded_agree[r][i]==a,(seed,condition,index,rule,r,i,recorded_agree[r][i],a)
                                if a:
                                    values = [v0,-1,-1]
                                    use = v0
                                    round_used += 1
                                else:
                                    values = [v0,(y+int(delta[3*r+1,i]))%4 if hit[3*r+1,i] else y,
                                              (y+int(delta[3*r+2,i]))%4 if hit[3*r+2,i] else y]
                                    counts = [values.count(x) for x in values]
                                    use = values[counts.index(max(counts))] if max(counts)>=2 else -1
                                    round_used += 3
                            assert recorded_fb[r][i]==values,(seed,condition,index,rule,r,i,recorded_fb[r][i],values)
                            assert applied[r][i]==use,(seed,condition,index,rule,r,i)
                            if use<0:
                                continue
                            chosen = cand_names[(r*CHOICES+k)*16+i]
                            slots = []
                            for role,j in enumerate(KINDS):
                                nm = chosen[role]
                                if nm not in tables[i][j] and len(tables[i][j])<4:
                                    tables[i][j].append(nm)
                                slots.append(tables[i][j].index(nm) if nm in tables[i][j] else -1)
                            room,lamp,off,on = slots
                            step(matrix[i],keys,room,lamp,off,on,obs,use)
                        assert recorded_consumed[r]==round_used,(seed,condition,index,rule,r,recorded_consumed[r],round_used)
                        if r+1 in CHECKS:
                            ci = CHECKS.index(r+1)
                            snap = doc['states'][ci]
                            assert snap['names']==tables,(seed,condition,index,rule,r)
                            gap = float(abs(np.asarray(snap['matrix'])-matrix).max())
                            worst = max(worst,gap)
                            assert gap<MARGIN,(seed,condition,index,rule,r,gap)
                    for ci,ckpt in enumerate(CHECKS):
                        snap = doc['states'][ci]
                        final_tables = snap['names']
                        addresses = (keys@np.asarray(snap['matrix'])).argmax(2)
                        predicted = np.empty((64,16),dtype=int)
                        for r in range(64):
                            rr = r%32
                            for i in range(16):
                                names = test_names[rr*16+i]
                                slots = [final_tables[i][j].index(names[role]) if names[role] in final_tables[i][j] else -1
                                         for role,j in enumerate(KINDS)]
                                if min(slots)<0:
                                    predicted[r,i] = -1
                                else:
                                    room,lamp,off,on = slots
                                    row = addresses[i,8*room:8*room+8]
                                    bit = queries[r,i][4+row[4+lamp]]
                                    predicted[r,i] = queries[r,i][row[on if bit else off]]
                        assert predicted.tolist()==doc['predictions'][ci],(seed,condition,index,rule,ckpt)
                        ok = predicted==targets
                        pair = ok[:32]&ok[32:]
                        changing = targets[:32]!=targets[32:]
                        live = sum(1 for i in range(16) for j in range(3) for key in final_tables[i][j] if key in code[i][j][:4])
                        extra = sum(1 for i in range(16) for j in range(3) for key in final_tables[i][j] if key not in code[i][j][:4])
                        expected[f'{seed}/{condition}/{index}/{rule}/{ckpt}'] = dict(
                            size=int(doc['sizes'][ci]),right=int(ok.sum()),pairs=int(pair.sum()),
                            changed=int(changing.sum()),hit=int((pair&changing).sum()),
                            missing=int((predicted==-1).sum()),live=int(live),extra=int(extra))
                    expected[f'{seed}/{condition}/{index}/{rule}/consumed'] = dict(total=int(sum(recorded_consumed)))
        block = {c:{str(m):{r:{k:expected[f'{seed}/{c}/{m}/{r}/{k}'] for k in list(map(str,CHECKS))+['consumed']}
                              for r in RULES}
                     for m in range(1 if c=='clean' else MAPS)} for c in CONDITIONS}
        groups[str(seed)] = block
        def num(condition,index,rule,key,ckpt='32'):
            return block[condition][str(index)][rule][ckpt][key]
        integrity = all(num(c,m,r,'missing')==0 and num(c,m,r,'extra')==0 and num(c,m,r,'live')==192
                        for c in CONDITIONS for m in range(1 if c=='clean' else MAPS) for r in RULES)
        def total(condition,rule):
            return sum(num(condition,m,rule,'pairs') for m in range(MAPS))
        single_total = sum(sum(num(c,m,'single','total','consumed') for m in range(1 if c=='clean' else MAPS))
                           for c in CONDITIONS)
        adaptive_total = sum(sum(num(c,m,'adaptive','total','consumed') for m in range(1 if c=='clean' else MAPS))
                             for c in CONDITIONS)
        triple_total = sum(sum(num(c,m,'triple','total','consumed') for m in range(1 if c=='clean' else MAPS))
                           for c in CONDITIONS)
        checks[str(seed)] = dict(integrity=integrity,
            gain_d2=total('d2','adaptive')>=total('d2','single')+10*MAPS,
            gain_d4=total('d4','adaptive')>=total('d4','single')+10*MAPS,
            gain_d8=total('d8','adaptive')>=total('d8','single')+10*MAPS,
            clean_cost=num('clean',0,'adaptive','pairs')>=num('clean',0,'single','pairs')-10,
            economy=adaptive_total<=2*single_total,
            consumed=dict(single=single_total,triple=triple_total,adaptive=adaptive_total))
    got = read(root/'decisions.json.gz')
    if got!=expected:
        for key in sorted(set(got)|set(expected)):
            if got.get(key)!=expected.get(key):
                print('DIFF',key,'score',got.get(key),'audit',expected.get(key))
    assert got==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v for k,v in d.items() if k!='consumed') for d in checks.values()))
    for name,value in read(root/'records.json').items():
        assert digest(root/name)==value
    print('Recounted adaptive agreement checks, re-queries, channel damage, memory changes and paired answers. Peak matrix gap',worst)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
