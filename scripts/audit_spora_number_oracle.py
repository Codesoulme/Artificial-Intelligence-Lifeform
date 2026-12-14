"""Frozen three-arm generation: does the original intervention help even with a known route?"""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_views as views
from spora.research_ttt_ntp import LowRankFastWeight

prior, audit, scope, torch = views.prior, views.audit, views.scope, views.torch
DATA = ROOT/'data/spora-number-oracle-v1.json'
SOURCE = ROOT/'runs/research/spora-number-views-v3-20261214'
PIN = 'e0779ffb525cc47f4145b028cd283c81f9a67cc79f21e4990ef5b53d3f32652b'
ARMS = ('parent','predicted','oracle')


def examples():
    rows = json.loads(DATA.read_text(encoding='utf-8'))
    seen = {r['question'] for r in views.examples()+views.study.examples()+prior.study.cases()}
    if (len(rows)!=16 or len({q for _,_,q,_ in rows}-seen)!=16
            or Counter(scope.target(f,t) for f,t,_,_ in rows)!={0:4,1:8,2:4}):
        raise ValueError('Unexpected oracle partition')
    return rows


def restore(tok):
    events,old,_,binding = views.inputs(tok)
    obj = audit.pinned_json(SOURCE/'result.json',PIN)
    if obj['bindings']!=binding or audit.sha(SOURCE/'state.pt')!=obj['state']:
        raise ValueError('Changed view experiment')
    state = torch.load(SOURCE/'state.pt',map_location='cpu',weights_only=True)
    scores,weights = views.evaluate(old,state['views'],events)
    if (obj['values']!=scores or state['weights'].keys()!=weights.keys()
            or any(not torch.equal(state['weights'][k],v) for k,v in weights.items())):
        raise ValueError('Could not reproduce frozen routing')
    router = LowRankFastWeight(weights['middle.keys'],weights['middle.values'])
    _,transfer,_ = views.study.baseline(tok)
    return router,transfer['active']


def bindings(rows,prompts):
    return dict(previous=PIN,script=audit.sha(Path(__file__)),data=audit.sha(DATA),
                inputs=audit.digest(audit.canonical([rows,prompts]).encode('utf-8')),
                model=audit.WEIGHT_SHA,layer=prior.LAYER,edit=prior.EDIT,budget=prior.receipt.BUDGET,
                native=True,synthetic=True,publishable=False)


def assignments(predictions,rows):
    if len(predictions)!=len(rows):
        raise ValueError('Missing prediction')
    return dict(parent=[scope.OFF]*len(rows),predicted=[d['factored'] for d in predictions],
                oracle=[scope.target(f,t) for f,t,_,_ in rows])


def generate(model,tok,prompts,bank,roles):
    sequences, measurements = [],[]
    layer = model.model.layers[prior.LAYER]
    for i in range(0,len(prompts),8):
        samples = []
        before = None

        def capture(_layer,_args,out):
            nonlocal before
            before = out[:, -1].float().clone()

        def measure(_layer,_args,out):
            delta = out[:, -1].float()-before
            samples.append(delta.norm(dim=1)/before.norm(dim=1).clamp_min(1e-8))

        # Hook registration order brackets the existing edit. No hidden states go to disk.
        with ExitStack() as stack:
            stack.callback(layer.register_forward_hook(capture).remove)
            stack.enter_context(prior.transfer.intervene(layer,bank,roles[i:i+8],**prior.EDIT))
            stack.callback(layer.register_forward_hook(measure).remove)
            sequences.extend(prior.receipt.run(model,tok,prompts[i:i+8]))
        measurements.extend(torch.stack(samples,dim=1).tolist())
        print('completed',len(sequences),'/',len(prompts),flush=True)
    return dict(sequences=sequences,measurements=measurements)


def inspect_changes(samples,roles,lengths):
    if len(samples)!=len(roles) or len(samples)!=len(lengths):
        raise ValueError('Incomplete measurements')
    for i,(ratios,role) in enumerate(zip(samples,roles,strict=True)):
        width = max(lengths[i//8*8:i//8*8+8])
        if len(ratios)!=width:
            raise ValueError('Missing decoder step')
        for step,ratio in enumerate(ratios):
            active = role!=scope.OFF and step<prior.EDIT['steps']
            # FP16 rounding occurs after clipping the float32 correction.
            if (type(ratio) is not float or not math.isfinite(ratio) or not 0<=ratio<=prior.EDIT['limit']+.001
                    or (ratio>0)!=active):
                raise ValueError('Unexpected intervention extent')


def summarize(tok,roles,outputs):
    if set(outputs)!=set(ARMS) or set(roles)!=set(ARMS):
        raise ValueError('Missing arm')
    size = len(tok)
    summary = {}
    by_action = {}
    for arm in ARMS:
        seqs = outputs[arm]['sequences']
        inspect_changes(outputs[arm]['measurements'],roles[arm],list(map(len,seqs)))
        changed,unfinished,missing,body = [],[],[],[]
        for i,(seq,role) in enumerate(zip(seqs,roles[arm],strict=True)):
            if (not 1<=len(seq)<=prior.receipt.BUDGET or tok.eos_token_id in seq[:-1]
                    or (len(seq)<prior.receipt.BUDGET and seq[-1]!=tok.eos_token_id)
                    or any(type(t)!=int or not 0<=t<size for t in seq)):
                raise ValueError('Invalid sequence')
            if by_action.setdefault((i,role),seq)!=seq:
                raise ValueError('Same action changed the output')
            parsed = prior.receipt.split_output(tok,seq,True)
            if not parsed['ended']:
                unfinished.append(i)
            if parsed['status']!='observed':
                missing.append(i)
            parent = outputs['parent']['sequences'][i]
            if seq!=parent:
                changed.append(i)
                if parsed['answer']!=prior.receipt.split_output(tok,parent,True)['answer']:
                    body.append(i)
        summary[arm] = dict(roles=roles[arm],changed=changed,body=body,truncated=unfinished,missing=missing)
    return summary


def review(tok,rows,outputs):
    for i,(_,_,question,_) in enumerate(rows):
        print(i,question)
        unique = {}
        for arm in ARMS:
            parsed = prior.receipt.split_output(tok,outputs[arm]['sequences'][i],True)
            key = parsed['ended'],parsed['status'],parsed['answer']
            unique.setdefault(key,[]).append(arm)
        for (ended,status,answer),names in unique.items():
            print(','.join(names),ended,status,' '.join(answer.split()))


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--verify',metavar='SHA256')
    cli.add_argument('--answers',action='store_true')
    args = cli.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL,local_files_only=True,trust_remote_code=False)
    router,bank = restore(tok)
    rows = examples()
    prompts = prior.prompts(tok,[q for _,_,q,_ in rows])
    bound = bindings(rows,prompts)
    result,path = args.root/'result.json',args.root/'middle.pt'
    if args.verify:
        obj = audit.pinned_json(result,args.verify)
        if obj['bindings']!=bound or obj['features']!=audit.sha(path) or set(obj['files'])!=set(ARMS):
            raise ValueError('Changed inputs')
        features = torch.load(path,weights_only=True,map_location='cpu')
    else:
        args.root.mkdir(exist_ok=False)
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL,local_files_only=True,trust_remote_code=False,dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        features = views.extract(model,tok,prompts)['middle']
        torch.save(features,path)
    predictions = scope.route(router,features)
    roles = assignments(predictions,rows)
    outputs,files = {},{}
    for arm in ARMS:
        artifact = args.root/(arm+'.json')
        if args.verify:
            outputs[arm] = audit.pinned_json(artifact,obj['files'][arm])
        else:
            print(arm,roles[arm],flush=True)
            outputs[arm] = generate(model,tok,prompts,None if arm=='parent' else bank.to(model.device),roles[arm])
            prior.receipt.readout.short.save(artifact,outputs[arm])
            files[arm] = audit.sha(artifact)
            print(arm,files[arm],flush=True)
    summary = summarize(tok,roles,outputs)
    if args.verify:
        if obj['predictions']!=predictions or obj['summary']!=summary:
            raise ValueError('Route or output mismatch')
        print('Verified stored measurements, frozen parameters, roles and sequences; no new generation.')
    else:
        audit.check_files()
        if bindings(examples(),prompts)!=bound or audit.sha(SOURCE/'result.json')!=PIN:
            raise ValueError('Protocol changed during generation')
        prior.receipt.readout.short.save(result,dict(bindings=bound,features=audit.sha(path),predictions=predictions,
            summary=summary,files=files,seconds=time.perf_counter()-started,peak=torch.cuda.max_memory_allocated()))
        print(audit.sha(result))
    print(summary)
    if args.answers:
        review(tok,rows,outputs)


if __name__=='__main__':
    main()
