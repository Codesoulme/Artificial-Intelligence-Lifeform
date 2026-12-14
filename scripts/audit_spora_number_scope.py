"""Reversible task routing for the frozen numeric edit; no chat or profile writes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_transfer as prior
from spora import research_number_scope as scope
from spora.research_revision_ledger import verify_ledger_events
from spora.research_revision_state import RevisionState

audit, torch = prior.audit, prior.torch
DATA = ROOT/'data/spora-number-scope-v1.json'
SOURCE = ROOT/'runs/research/spora-number-transfer-v1-20261214'
PIN = '4ace9840051091a12d2fe68da24138ba785ab105480f9f99739b1ea174ce621a'
TRAIN, TEST = ('alpha','beta'), ('first','second')
NATIVE = {('code','gap'),('code','lookup'),('count','total'),('count','gap'),
          ('both','gap'),('undefined','total')}
KIND = 'synthetic.number_scope.v1'


def fixtures(data):
    rows, people, objects = [], set(), set()
    for group in TRAIN+TEST:
        spec = data[group]
        for i,(name,item,unit,counts,codes) in enumerate(spec['items']):
            if (name in people or item in objects or len(counts)!=2 or len(codes)!=2
                    or set(counts)&set(codes)):
                raise ValueError('Overlap or ambiguous numeric fixture')
            people.add(name)
            objects.add(item)
            args = dict(name=name,item=item,unit=unit)
            for field,pattern in zip(scope.FIELDS,spec['facts']):
                pair = [pattern.format(day=day,c=c,n=n,**args)
                        for day,c,n in zip(prior.receipt.WHEN,codes,counts,strict=True)]
                facts = ''.join(pair[::-1] if i%2 else pair)
                for task,query in zip(scope.TASKS,spec['tasks']):
                    text = facts+query.format(**args)
                    rows.append(dict(group=group,question=text,field=field,task=task,
                        native=group in TEST and i==0 and (field,task) in NATIVE))
                    if field=='code' and task=='gap':
                        for j,extra in enumerate(spec.get('extra',[])):
                            rows.append(dict(group=group,question=extra.format(question=text),field='code',
                                             task='other',native=group in TEST and i==0 and j==0))
        for j,text in enumerate(spec['controls']):
            rows.append(dict(group=group,question=text,field='other',task='other',native=group in TEST and j==0))
    if (Counter(r['group'] for r in rows)!=dict(alpha=44,beta=64,first=64,second=64)
            or len({r['question'] for r in rows})!=len(rows) or sum(r['native'] for r in rows)!=16):
        raise ValueError('Invalid scope partitions')
    return rows


def schedule(rows):
    for action in ('confirm','revoke'):
        for group in TRAIN:
            batch = []
            for i,r in enumerate(rows):
                if r['group']!=group:
                    continue
                payload = dict(action=action,group=group,question=r['question'])
                if action=='confirm':
                    payload.update(field=r['field'],task=r['task'])
                else:
                    payload.update(target=f'confirm:{i}')
                batch.append((f'{action}:{i}',payload))
            yield batch


def simulate(rows):
    ledger = RevisionState()
    for batch in schedule(rows):
        for key,payload in batch:
            ledger.append_ledger_event(KIND,payload,source='system',confidence=0.,event_id=key,idempotency_key=key)
    return ledger.ledger_events


def replay(rows,events):
    verify_ledger_events(events)
    support, phases, offset = {}, [{}], 0
    for batch in schedule(rows):
        for (key,expected),event in zip(batch,events[offset:offset+len(batch)],strict=True):
            p = event['payload']
            if (audit.canonical(p)!=audit.canonical(expected) or event['kind']!=KIND
                    or event['source']!='system' or event['confidence']!=0.
                    or event['event_id']!=key or event['idempotency_key']!=key):
                raise ValueError('Foreign scope evidence')
            if p['action']=='confirm':
                support[p['question']] = (p['field'],p['task'])
            else:
                del support[p['question']]
        phases.append(support.copy())
        offset += len(batch)
    if len(events)!=offset or support:
        raise ValueError('Unexpected feedback tail')
    return phases


def baseline(tok):
    obj = audit.pinned_json(SOURCE/'result.json',PIN)
    states,reader = prior.restore(tok)
    if (prior.bindings(prior.plan(tok,states))!=obj['bindings'] or audit.sha(SOURCE/'state.pt')!=obj['state']):
        raise ValueError('Changed transfer source')
    state = torch.load(SOURCE/'state.pt',map_location='cpu',weights_only=True)
    decisions,arms = prior.routes(states,reader,state)
    if (not torch.equal(arms['learned'][0],state['active']) or decisions!=obj['decisions']
            or prior.summary(tok,arms,obj['outputs'])!=obj['summary']):
        raise ValueError('Transfer replay mismatch')
    return reader,state,obj


def metrics(rows,decisions):
    result = Counter()
    for r,d in zip(rows,decisions,strict=True):
        gold = scope.target(r['field'],r['task'])
        result.update(n=1,positive=int(gold!=scope.OFF),field=int(d['field']==r['field']),
                      task=int(d['task']==r['task']))
        for arm in ('previous','direct','factored','consensus'):
            pred = d[arm]
            suffix = ('extra' if gold==scope.OFF and pred!=scope.OFF else 'miss' if pred==scope.OFF and gold!=scope.OFF
                      else 'wrong_direction' if pred!=gold else 'hit' if gold!=scope.OFF else 'off')
            result[arm+'_'+suffix] += 1
    return dict(result)


def rebuild(rows,features,events,reader):
    scope.validate(features)
    words = {r['question']:v for r,v in zip(rows,features,strict=True) if r['group'] in TRAIN}
    old = [reader.read(x)['local'] for x in features]
    phases,tensors = [],{}
    for step,support in enumerate(replay(rows,events)):
        bank = scope.fit(words,support)
        if bank is not None:
            tensors[f'{step}.keys'],tensors[f'{step}.values'] = bank.keys,bank.values
        preds = [dict(d,previous=q) for d,q in zip(scope.route(bank,features),old,strict=True)]
        grouped = {}
        for g in TRAIN+TEST+('regression',):
            pairs = [(r,d) for r,d in zip(rows,preds,strict=True) if r['group']==g]
            if pairs:
                grouped[g] = metrics(*zip(*pairs))
        phases.append(dict(size=len(support),scores=grouped,predictions=preds))
    beta = {r['question']:(r['field'],r['task']) for r in rows if r['group']=='beta'}
    independent = scope.fit(words,beta)
    if (phases[0]!=phases[-1] or not torch.equal(tensors['3.keys'],independent.keys)
            or not torch.equal(tensors['3.values'],independent.values)):
        raise ValueError('Numeric scope rollback drift')
    return phases,tensors


def bindings(rows,inputs):
    return dict(synthetic=True,publishable=False,previous=PIN,model=audit.WEIGHT_SHA,
                data=audit.sha(DATA),script=audit.sha(Path(__file__)),module=audit.sha(Path(scope.__file__)),
                inputs=audit.digest(audit.canonical([rows,inputs]).encode('utf-8')))


def examples():
    rows = fixtures(json.loads(DATA.read_text(encoding='utf-8')))
    for row in prior.cases():
        label = row['label']
        rows.append(dict(group='regression',question=row['question'],native=True,
                         field='other' if label is None else scope.FIELDS[label],
                         task='other' if label is None else 'gap'))
    used = {r['question'] for r in prior.study.cases()}
    if len({r['question'] for r in rows}-used)!=len(rows):
        raise ValueError('Duplicate from earlier experiment')
    return rows


def extract(model,tok,inputs):
    vectors = []
    for i in range(0,len(inputs),8):
        h = prior.forward(model,prior.batch(model,tok,inputs[i:i+8]))[:, -1].float().cpu()
        vectors.append(prior.study.F.normalize(h,dim=1))
    return torch.cat(vectors)


def compare(tok,roles,outputs,reference):
    parent = outputs['fresh_parent']+reference
    if len(parent)!=32 or len(roles)!=32 or set(outputs)!={'fresh_parent','scoped'}:
        raise ValueError('Unexpected generation layout')
    size = len(tok)
    changes, truncated, unclosed = [],[],[]
    for i,(role,before,after) in enumerate(zip(roles,parent,outputs['scoped'],strict=True)):
        if before!=after:
            if role==scope.OFF:
                raise ValueError('Inactive sample changed')
            changes.append(i)
        for name,seq in [('parent',before),('scoped',after)]:
            if (not 1<=len(seq)<=prior.receipt.BUDGET or tok.eos_token_id in seq[:-1]
                    or (len(seq)<prior.receipt.BUDGET and seq[-1]!=tok.eos_token_id)
                    or any(type(t)!=int or not 0<=t<size for t in seq)):
                raise ValueError('Invalid generation')
            split = prior.receipt.split_output(tok,seq,True)
            if not split['ended']:
                truncated.append([name,i])
            if split['status']!='observed':
                unclosed.append([name,i])
    return dict(roles=roles,changed=changes,truncated=truncated,unclosed=unclosed)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--verify',metavar='SHA256')
    cli.add_argument('--answers',action='store_true')
    args = cli.parse_args()
    root = args.root
    path,result = root/'state.pt',root/'result.json'
    started = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL,local_files_only=True,trust_remote_code=False)
    reader,state,old = baseline(tok)
    rows = examples()
    inputs = prior.prompts(tok,[r['question'] for r in rows])
    bound = bindings(rows,inputs)
    if args.verify:
        obj = audit.pinned_json(result,args.verify)
        if obj['bindings']!=bound or obj['state']!=audit.sha(path):
            raise ValueError('Changed scope experiment')
        saved = torch.load(path,map_location='cpu',weights_only=True)
        features,events = saved.pop('features'),obj['events']
    else:
        root.mkdir(exist_ok=False)
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        features = torch.cat([extract(model,tok,inputs[:-16]),state['features']])
        events = simulate(rows)
    if not torch.equal(features[-16:],state['features']):
        raise ValueError('Regression features drifted')
    phases,tensors = rebuild(rows,features,events,reader)
    final = phases[2]
    for g in TEST+('regression',):
        print(g,final['scores'][g],flush=True)
    selected = [i for i,r in enumerate(rows) if r['native']]
    prompts = [inputs[i] for i in selected]
    roles = [final['predictions'][i]['consensus'] for i in selected]
    reference = old['outputs']['parent']
    if args.verify:
        outputs = obj['outputs']
        if (obj['phases']!=phases or set(saved)!=set(tensors) or any(not torch.equal(saved[k],v) for k,v in tensors.items())
                or obj['summary']!=compare(tok,roles,outputs,reference)):
            raise ValueError('Scope reconstruction mismatch')
        print('Verified learned parameters, feedback, rollback, routes and sequences. No new inference.')
    else:
        torch.save(dict(features=features,**tensors),path)
        print('parent: 16 new cases; 16 previous parent sequences are pinned',flush=True)
        outputs = dict(fresh_parent=prior.receipt.run(model,tok,prompts[:16]))
        outputs.update(prior.generate(model,tok,prompts,dict(scoped=(state['active'],roles))))
        summary = compare(tok,roles,outputs,reference)
        audit.check_files()
        if (bindings(rows,inputs)!=bound or audit.sha(SOURCE/'result.json')!=PIN
                or audit.sha(SOURCE/'state.pt')!=old['state']):
            raise ValueError('Source changed')
        obj = dict(bindings=bound,events=events,state=audit.sha(path),phases=phases,outputs=outputs,
                   summary=summary,seconds=time.perf_counter()-started,peak=torch.cuda.max_memory_allocated())
        prior.receipt.readout.short.save(result,obj)
        print(audit.sha(result))
    print(obj['summary'])
    if args.answers:
        for i,(before,after) in enumerate(zip(outputs['fresh_parent']+reference,outputs['scoped'],strict=True)):
            print(i,rows[selected[i]]['question'])
            for name,seq in [('before',before),('after',after)]:
                if name=='after' and before==after:
                    continue
                parsed = prior.receipt.split_output(tok,seq,True)
                print(name,parsed['ended'],' '.join(parsed['answer'].split()))


if __name__ == '__main__':
    main()
