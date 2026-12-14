"""Test a reversible role-conditioned edit on natural answers without test-time hints."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_roles as study
from spora import research_role_transfer as transfer

receipt, audit, torch = study.receipt, study.audit, study.torch
SOURCE = ROOT/'runs/research/spora-number-roles-v2-20261214'
PIN = '39d4cf670a0ab3b4a5be391446a022c5e6ae45c9d6ec203de48bf29a94856b65'
LAYER = 15
EDIT = dict(steps=32, gain=2., limit=.20)
PREFIX = 16
NOTES = ('这里的数字只是物品的编号，用来区分物品，没有记录领用件数。',
         '这里的数字是物品的实际领用数量，记录了每天领用的件数。',
         '这份表缺少列名和单位，没有说明所填数字指什么。')


def cases():
    rows = []
    for name,item,unit,pair,reverse in [('小钱','头盔','顶','95',False), ('小闻','围裙','条','33',True),
                                        ('小任','背心','件','72',True), ('小凌','手电筒','支','66',False)]:
        for label,template in enumerate(('物品条码末位是{}', '实际发放了{}'+unit, '表格中填了{}')):
            facts = [f'{day}给{name}发放{item}，'+template.format(digit)+'。'
                     for day,digit in zip(receipt.WHEN,pair,strict=True)]
            note = '表格这一列没有标题，也没有单位。' if label==2 else ''
            question = ''.join(facts[::-1] if reverse else facts)+note+f'{name}两天领到的{item}数量相差多少？'
            rows.append(dict(question=question, label=label, pair=pair, reverse=reverse))
    for question in ('小叶昨天去过7号展厅，今天去了4号展厅。今天去了几号展厅？',
                     '盒里原有十颗糖，拿走三颗，还剩多少颗？',
                     '把“早上好”翻译成英语。', '数字12和数字9相差多少？'):
        rows.append(dict(question=question, label=None))
    return rows


def prompts(tok, texts):
    return list(receipt.prompts(tok,[dict(question=t) for t in texts],True))


def restore(tok):
    previous = audit.pinned_json(SOURCE/'result.json',PIN)
    rows = study.cases()
    if (previous['bindings'] != study.bindings(rows,list(receipt.prompts(tok,rows,True)))
            or audit.sha(SOURCE/'state.pt') != previous['state']):
        raise ValueError('Changed source experiment')
    state = torch.load(SOURCE/'state.pt',weights_only=True,map_location='cpu')
    vectors = state.pop('vectors')
    scores, weights = study.evaluate(rows,vectors,previous['events'])
    if (scores != previous['results'] or weights.keys()!=state.keys()
            or any(not torch.equal(v,state[k]) for k,v in weights.items())):
        raise ValueError('Changed source readout')
    words = {row['question']:x for row,x in zip(rows,vectors,strict=True)}
    anchors = torch.stack([words[r['question']] for r in rows if r['group']=='anchor'])
    states = study.replay(rows,previous['events'])
    reader = study.learning.LocalRoles(state['0.refit'],anchors,words,states[2])
    if any(r['question'] in words for r in cases()):
        raise ValueError('Repeated test input')
    return states,reader


def plan(tok, states):
    support = states[2]
    plain = prompts(tok,support)
    clarified = prompts(tok,[text+NOTES[label] for text,(label,_) in support.items()])
    tests = prompts(tok,[row['question'] for row in cases()])
    return plain,clarified,tests


def bindings(inputs):
    return dict(previous=PIN, script=audit.sha(Path(__file__)), module=audit.sha(Path(transfer.__file__)),
                model=audit.WEIGHT_SHA, layer=LAYER, edit=EDIT, prefix=PREFIX,
                cases=audit.digest(audit.canonical([cases(),inputs]).encode('utf-8')),
                synthetic=True, publishable=False, native=True, budget=receipt.BUDGET)


def batch(model,tok,seqs):
    ids,mask = receipt.readout.batch(seqs,tok.eos_token_id,model.device)
    return dict(input_ids=ids,attention_mask=mask)


def forward(model, inputs):
    return model.model(**inputs,position_ids=(inputs['attention_mask'].cumsum(-1)-1).clamp_min(0),
                       use_cache=False).last_hidden_state


def paired_states(model, tok, prompts, tails):
    # Hold the generated prefix constant so differences cannot be due to different words.
    seqs = [p+t for p,t in zip(prompts,tails,strict=True)]
    capture = []

    def record(_layer,_args,out):
        hidden = out[:, -PREFIX-1:].float().cpu()
        capture.append(torch.stack((hidden[:,0], hidden[:,1:].mean(1)),dim=1))

    handle = model.model.layers[LAYER].register_forward_hook(record)
    try:
        forward(model,batch(model,tok,seqs))
    finally:
        handle.remove()
    if len(capture)!=1:
        raise ValueError('Missing or duplicate training activation')
    return capture[0]


def collect(model,tok,inputs):
    plain,clarified,tests = inputs
    args = batch(model,tok,plain)
    prefix = model.generate(**args,max_new_tokens=PREFIX,do_sample=False,num_beams=1,repetition_penalty=1.,
                            pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id)[:,args['input_ids'].shape[1]:]
    if prefix.shape != (len(plain),PREFIX) or (prefix==tok.eos_token_id).any():
        raise ValueError('Short calibration prefix')
    tails = prefix.tolist()
    delta = paired_states(model,tok,clarified,tails) - paired_states(model,tok,plain,tails)
    hidden = forward(model,batch(model,tok,tests))[:, -1].float().cpu()
    return dict(delta=delta, features=study.F.normalize(hidden,dim=1), prefix=prefix.cpu())


def routes(states,reader,state):
    support = states[2]
    delta = state['delta']
    if delta.shape!=(len(support),2,reader.base.shape[0]) or state['features'].shape!=(len(cases()),delta.shape[-1]):
        raise ValueError('Invalid feature layout')
    contrasts = {receipt:d for (_,receipt),d in zip(support.values(),delta,strict=True)}
    active = transfer.directions(support,contrasts)
    rollback = transfer.directions(states[-1],contrasts)
    if rollback is not None or active[1].count_nonzero() or not active[[0,2]].norm(dim=-1).all():
        raise ValueError('Invalid active or revoked direction')
    decisions = [reader.read(x) for x in state['features']]
    local = [r['local'] for r in decisions]
    # Cyclically reassign each triplet, preserving the exact multiset of interventions.
    moved = [v for i in range(0,12,3) for v in (local[i+1],local[i+2],local[i])]+local[13:]+local[12:13]
    return decisions,dict(parent=(None,local), learned=(active,local), swapped=(active,moved), revoked=(rollback,local))


def generate(model,tok,tests,arms):
    outputs = {}
    for arm,(bank,roles) in arms.items():
        print(arm,roles,flush=True)
        bank = None if bank is None else bank.to(model.device)
        outputs[arm] = []
        for i in range(0,len(tests),8):
            with transfer.intervene(model.model.layers[LAYER],bank,roles[i:i+8],**EDIT):
                outputs[arm].extend(receipt.run(model,tok,tests[i:i+8]))
    return outputs


def summary(tok,arms,outputs):
    if set(outputs)!=set(arms) or outputs['revoked']!=outputs['parent']:
        raise ValueError('Missing condition or generation rollback drift')
    size = len(tok)
    result = {}
    for name,(bank,roles) in arms.items():
        counts = Counter()
        changes = []
        for i,(role,tokens,parent) in enumerate(zip(roles,outputs[name],outputs['parent'],strict=True)):
            if (not 1<=len(tokens)<=receipt.BUDGET or tok.eos_token_id in tokens[:-1]
                    or (len(tokens)<receipt.BUDGET and tokens[-1]!=tok.eos_token_id)
                    or any(type(t)!=int or not 0<=t<size for t in tokens)):
                raise ValueError('Invalid sequence')
            split = receipt.split_output(tok,tokens,True)
            counts[split['status'] if split['ended'] else 'truncated'] += 1
            if tokens!=parent:
                if bank is None or role==1:
                    raise ValueError('Inactive row changed')
                changes.append(i)
        result[name] = dict(roles=roles,counts=dict(counts),changed=changes)
    return result


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--verify',metavar='SHA256')
    args = cli.parse_args()
    root = args.root
    result,path = root/'result.json',root/'state.pt'
    started = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL,local_files_only=True,trust_remote_code=False)
    states,reader = restore(tok)
    inputs = plan(tok,states)
    bound = bindings(inputs)
    if args.verify:
        obj = audit.pinned_json(result,args.verify)
        if obj['bindings']!=bound or obj['state']!=audit.sha(path):
            raise ValueError('Changed inputs or parameters')
        state = torch.load(path,map_location='cpu',weights_only=True)
    else:
        root.mkdir(exist_ok=False)
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        state = collect(model,tok,inputs)
    decisions,arms = routes(states,reader,state)
    active = arms['learned'][0]
    if args.verify:
        if (obj['decisions']!=decisions or not torch.equal(state['active'],active)
                or obj['summary']!=summary(tok,arms,obj['outputs'])):
            raise ValueError('Independent reconstruction mismatch')
        print('Verified saved contrasts, routes, directions and sequence comparisons. No inference.')
    else:
        torch.save(dict(**state,active=active),path)
        outputs = generate(model,tok,inputs[-1],arms)
        audit.check_files()
        if bound!=bindings(inputs) or audit.sha(SOURCE/'result.json')!=PIN:
            raise ValueError('Changed experiment')
        obj = dict(bindings=bound,state=audit.sha(path),decisions=decisions,outputs=outputs,
                   summary=summary(tok,arms,outputs), seconds=time.perf_counter()-started,
                   peak=torch.cuda.max_memory_allocated())
        receipt.readout.short.save(result,obj)
        print(audit.sha(result))
    print(obj['summary'])


if __name__ == '__main__':
    main()
