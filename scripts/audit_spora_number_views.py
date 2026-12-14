"""Compare last-position and pooled scope reads on new objects, using the same feedback."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_scope as study

prior, audit, scope, torch = study.prior, study.audit, study.scope, study.torch
F = torch.nn.functional
SOURCE = ROOT/'runs/research/spora-number-scope-v1-20261214'
PIN = 'e3a56db941a937bf14fbe2390b53312cbc06c1a77319ee85b1e88e3173e6b101'
DATA = ROOT/'data/spora-number-views-v1.json'


def examples():
    original = json.loads(study.DATA.read_text(encoding='utf-8'))
    extra = json.loads(DATA.read_text(encoding='utf-8'))
    if set(extra)!=set(study.TEST):
        raise ValueError('Only new evaluation groups allowed')
    for pos in (0,1):
        seen = {item[pos] for group in original.values() for item in group['items']}
        if any(item[pos] in seen for group in extra.values() for item in group['items']):
            raise ValueError('Reused object or person')
    rows = study.fixtures({**original,**extra})
    previous = {r['question'] for r in study.examples()+prior.study.cases()}
    if any(r['question'] in previous for r in rows if r['group'] in study.TEST):
        raise ValueError('Duplicate test case')
    return rows


def pool(hidden,mask):
    if hidden.shape[:2]!=mask.shape or not mask.any(dim=1).all():
        raise ValueError('Invalid pooling mask')
    h = F.normalize(hidden.float(),dim=-1)
    pooled = h.masked_fill(~mask.bool().unsqueeze(-1),0).sum(1)
    return F.normalize(pooled,dim=1)


def extract(model,tok,seqs):
    views = {key:[] for key in ('last','mean','middle')}
    for i in range(0,len(seqs),8):
        batch = prior.batch(model,tok,seqs[i:i+8])
        mask = batch['attention_mask']

        def record(_layer,_args,out):
            views['middle'].append(pool(out,mask).cpu())

        handle = model.model.layers[prior.LAYER].register_forward_hook(record)
        try:
            hidden = prior.forward(model,batch)
        finally:
            handle.remove()
        views['last'].append(F.normalize(hidden[:,-1].float().cpu(),dim=1))
        views['mean'].append(pool(hidden,mask).cpu())
    return {k:torch.cat(v) for k,v in views.items()}


def partition(seqs,stop,width,pad):
    # Recreate the training batch geometry without using held-out inputs as padding.
    start = stop//8*8
    if not start<stop<len(seqs) or max(map(len,seqs[start:stop]))>width:
        raise ValueError('Unexpected calibration batch')
    return seqs[:stop]+[[pad]*width for _ in range(-stop%8)],seqs[stop:]


def evaluate(rows,views,events):
    if set(views)!={'last','mean','middle'}:
        raise ValueError('Missing view')
    support = study.replay(rows,events)[2]
    predictions,params = {},{}
    test = [r for r in rows if r['group'] in study.TEST]
    for key,x in views.items():
        scope.validate(x)
        words = {r['question']:v for r,v in zip(rows,x,strict=True) if r['group'] in study.TRAIN}
        if set(words)!=set(support):
            raise ValueError('Unexpected training partition')
        bank = scope.fit(words,support)
        params[key+'.keys'],params[key+'.values'] = bank.keys,bank.values
        queries = torch.stack([v for r,v in zip(rows,x,strict=True) if r['group'] in study.TEST])
        predictions[key] = scope.route(bank,queries)
    for key in ('mean','middle'):
        predictions[key+'_last'] = [scope.decide(a['field'],b['task'],b['direct'])
                                    for a,b in zip(predictions[key],predictions['last'],strict=True)]
    scores = {}
    for key,preds in predictions.items():
        scores[key] = {}
        for group in study.TEST:
            pairs = [(r,dict(d,previous=scope.OFF)) for r,d in zip(test,preds,strict=True) if r['group']==group]
            scores[key][group] = {k:v for k,v in study.metrics(*zip(*pairs)).items() if not k.startswith('previous_')}
    return dict(scores=scores,predictions=predictions),params


def inputs(tok):
    original = audit.pinned_json(SOURCE/'result.json',PIN)
    old = study.examples()
    old_inputs = prior.prompts(tok,[r['question'] for r in old])
    if (study.bindings(old,old_inputs)!=original['bindings'] or audit.sha(SOURCE/'state.pt')!=original['state']):
        raise ValueError('Changed source')
    rows = examples()
    seqs = prior.prompts(tok,[r['question'] for r in rows])
    stop = len(study.replay(rows,original['events'])[2])
    start = stop//8*8
    binding = dict(synthetic=True,publishable=False,previous=PIN,model=audit.WEIGHT_SHA,
                   stop=stop,train_width=max(map(len,old_inputs[start:start+8])),
                   layer=prior.LAYER,script=audit.sha(Path(__file__)),data=audit.sha(DATA),
                   inputs=audit.digest(audit.canonical([rows,seqs]).encode('utf-8')))
    return original['events'],rows,seqs,binding


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--verify',metavar='SHA256')
    args = cli.parse_args()
    path,result = args.root/'state.pt',args.root/'result.json'
    started_at = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL,local_files_only=True,trust_remote_code=False)
    events,rows,seqs,binding = inputs(tok)
    if args.verify:
        obj = audit.pinned_json(result,args.verify)
        if obj['bindings']!=binding or obj['state']!=audit.sha(path):
            raise ValueError('View source mismatch')
        state = torch.load(path,map_location='cpu',weights_only=True)
        views = state['views']
    else:
        args.root.mkdir(exist_ok=False)
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL,local_files_only=True,trust_remote_code=False,dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        stop = binding['stop']
        train,test = partition(seqs,stop,binding['train_width'],tok.eos_token_id)
        training = extract(model,tok,train)
        held = extract(model,tok,test)
        views = {k:torch.cat((v[:stop],held[k])) for k,v in training.items()}
        start = stop//8*8
        mixed = extract(model,tok,seqs[start:start+8])['last'][:stop-start]
        drift = dict(mixed_width=max(map(len,seqs[start:start+8])),
                     changed=int((mixed!=views['last'][start:stop]).any(dim=1).sum()),
                     maximum=float((mixed-views['last'][start:stop]).abs().max()))
        print('training padding contrast',binding['train_width'],drift,flush=True)
    values,weights = evaluate(rows,views,events)
    frozen = torch.load(SOURCE/'state.pt',map_location='cpu',weights_only=True)
    if (not torch.equal(views['last'][:binding['stop']],frozen['features'][:binding['stop']])
            or any(not torch.equal(weights['last.'+k],frozen['2.'+k]) for k in ('keys','values'))):
        raise ValueError('Last-position reference changed')
    if args.verify:
        if (values!=obj['values'] or state['weights'].keys()!=weights.keys()
                or any(not torch.equal(v,state['weights'][k]) for k,v in weights.items())):
            raise ValueError('View replay mismatch')
        print('Verified frozen training, all views and predictions. No new inference.')
    else:
        audit.check_files()
        if inputs(tok)[-1]!=binding:
            raise ValueError('Changed source during extraction')
        torch.save(dict(views=views,weights=weights),path)
        prior.receipt.readout.short.save(result,dict(bindings=binding,state=audit.sha(path),values=values,drift=drift,
            seconds=time.perf_counter()-started_at,peak=torch.cuda.max_memory_allocated()))
        print(audit.sha(result))
    for key,scores in values['scores'].items():
        print(key,scores)


if __name__=='__main__':
    main()
