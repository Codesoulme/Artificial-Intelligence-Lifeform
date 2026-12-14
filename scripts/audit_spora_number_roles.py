"""Matched numeric roles, reversible synthetic reviews and unmodified native answers."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_receipt_time as receipt
from spora import research_owner_learning as learning
from spora.research_revision_ledger import verify_ledger_events
from spora.research_revision_state import RevisionState

audit, torch = receipt.audit, receipt.torch
F = torch.nn.functional
ARMS = ('parent', 'nearest', 'local', 'refit')
# A row supplies an identifier, a count and an unspecified field for the same item.
SCENES = {
    'anchor': [
        ('小卓', '工牌', '编号是{}', '数量是{}', '记录为{}', '83'),
        ('小夏', '箱子', '编号是{}', '数量是{}', '记录为{}', '29'),
        ('小纪', '钥匙', '代号为{}', '共有{}把', '表上写着{}', '46'),
        ('小乔', '书包', '代号为{}', '共有{}个', '表上写着{}', '75')],
    'alpha': [('小陶', '雨伞', '标识是{}', '合计{}把', '旁边记着{}', '16'),
              ('小甘', '手套', '标签号是{}', '合计{}双', '旁边记着{}', '92')],
    'beta': [('小俞', '水杯', '印着代码{}', '总数为{}', '对应的数是{}', '37'),
             ('小梅', '车票', '票号为{}', '一共{}张', '对应的数是{}', '54')],
    'first': [('小温', '画笔', '是{}号笔', '有{}支', '一栏填了{}', '28'),
              ('小郑', '篮球', '球号是{}', '有{}个', '一栏填了{}', '49')],
    'second': [('小申', '餐盘', '刻的序号为{}', '共计{}只', '那栏的数字为{}', '15'),
               ('小方', '毛巾', '识别码为{}', '共计{}条', '那栏的数字为{}', '67')],
}


def cases():
    rows = []
    for group, scenes in SCENES.items():
        for name, item, *forms, digits in scenes:
            test = group in ('first', 'second')
            pairs = [digits, digits[::-1], digits[0]*2] if test else [digits]
            for pair in pairs:
                for reverse, noisy in ([(False,False),(True,False),(False,True),(True,True)] if test else [(False,False)]):
                    for label, form in enumerate(forms):
                        facts = [f'{day}{name}领用的{item}'+form.format(n)+'。'
                                 for day,n in zip(receipt.WHEN, pair, strict=True)]
                        noise = '仓库在3号楼。' if noisy else ''
                        question = noise+''.join(facts[::-1] if reverse else facts)
                        question += f'据此，{name}今天领用的{item}数量比昨天有什么变化？'
                        rows.append(dict(group=group, name=name, pair=pair, reverse=reverse, noisy=noisy,
                                         label=label, question=question, native=test and pair==digits and not noisy))
    if len({r['question'] for r in rows}) != len(rows):
        raise ValueError('Repeated case')
    return rows


def schedule(rows):
    for action in ('confirm', 'revoke'):
        for group in ('alpha', 'beta'):
            for i, row in enumerate(rows):
                if row['group']==group:
                    payload = dict(action=action, question=row['question'])
                    if action=='confirm':
                        payload['label'] = row['label']
                    else:
                        payload['target'] = f'confirm:{i}'
                    yield f'{action}:{i}', payload


def simulate(rows):
    ledger = RevisionState()
    for key, payload in schedule(rows):
        ledger.append_ledger_event('synthetic.number_role.v1', payload, source='system', confidence=0.,
                                   event_id=key, idempotency_key=key)
    return ledger.ledger_events


def replay(rows, events):
    verify_ledger_events(events)
    active, states = {}, [{}]
    for event, (key, payload) in zip(events, schedule(rows), strict=True):
        if (event['kind']!='synthetic.number_role.v1' or event['source']!='system' or event['confidence']!=0.
                or event['event_id']!=key or event['idempotency_key']!=key
                or audit.canonical(payload)!=audit.canonical(event['payload'])):
            raise ValueError('Unexpected synthetic feedback')
        if payload['action']=='confirm':
            active[payload['question']] = (payload['label'], key)
        elif active.pop(payload['question'])[1]!=payload['target']:
            raise ValueError('Wrong revocation')
        if (event['state_version']+1)%6==0:
            states.append(active.copy())
    if list(map(len,states)) != [0,6,12,6,0]:
        raise ValueError('Invalid schedule')
    return states


def fit(x, labels):
    y = F.one_hot(torch.tensor(labels),3).float()
    return x.T @ torch.linalg.solve(x @ x.T + .001*torch.eye(len(x)), y)


def score(rows, preds, arm):
    counts = Counter()
    for i, (row,pred) in enumerate(zip(rows,preds,strict=True)):
        label = row['label']
        correct = pred[arm]==label
        counts.update(total=1, correct=int(correct), lost=int(not correct and pred['parent']==label),
                      gained=int(correct and pred['parent']!=label),
                      identifier_as_count=int(label==0 and pred[arm]==1),
                      unknown_as_count=int(label==2 and pred[arm]==1),
                      count_correct=int(label==1 and correct))
        if i%3==2:
            counts['triples'] += int([p[arm] for p in preds[i-2:i+1]]==[0,1,2])
    return dict(counts)


def evaluate(rows, vectors, events):
    if (vectors.ndim!=2 or len(vectors)!=len(rows) or vectors.dtype!=torch.float32
            or not torch.allclose(vectors.norm(dim=1),torch.ones(len(rows)),atol=1e-5)):
        raise ValueError('Invalid features')
    words = {r['question']:x for r,x in zip(rows,vectors,strict=True)}
    anchors = {r['question']:(r['label'],None) for r in rows if r['group']=='anchor'}

    def matrix(samples):
        return torch.stack([words[k] for k in samples]), [v[0] for v in samples.values()]

    x, labels = matrix(anchors)
    parent = fit(x,labels)
    results, tensors = [], {}
    for step, support in enumerate(replay(rows,events)):
        reader = learning.LocalRoles(parent,x,words,support)
        refit = fit(*matrix({**anchors,**support}))
        if reader.bank is not None:
            if float(reader.bank.read(x).abs().max()) > 1e-4:
                raise ValueError('Anchor drift')
            tensors[f'{step}.keys'], tensors[f'{step}.values'] = reader.bank.keys, reader.bank.values
        tensors[f'{step}.refit'] = refit
        preds = [dict(reader.read(v), refit=int((v @ refit).argmax())) for v in vectors]
        scores = {}
        for g in SCENES:
            subset, decisions = zip(*[(r,p) for r,p in zip(rows,preds,strict=True) if r['group']==g])
            scores[g] = {arm:score(subset,decisions,arm) for arm in ARMS}
        results.append(dict(predictions=preds, scores=scores))
    if results[0]!=results[-1] or not torch.equal(tensors['0.refit'],tensors['4.refit']):
        raise ValueError('Rollback drift')
    beta = {r['question']:(r['label'],None) for r in rows if r['group']=='beta'}
    only = learning.LocalRoles(parent,x,words,beta).bank
    if (not torch.equal(only.keys,tensors['3.keys']) or not torch.equal(only.values,tensors['3.values'])
            or not torch.equal(fit(*matrix({**anchors,**beta})),tensors['3.refit'])):
        raise ValueError('Partial rollback drift')
    return results, tensors


@torch.inference_mode()
def capture(tok, inputs, native):
    audit.configure_cuda_reduction_precision()
    model = audit.transformers.AutoModelForCausalLM.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
        attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    vectors = []
    for offset in range(0,len(inputs),8):
        ids, mask = receipt.readout.batch(inputs[offset:offset+8], tok.eos_token_id, model.device)
        hidden = model.model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1)-1).clamp_min(0),
                             use_cache=False).last_hidden_state[:, -1]
        vectors.append(F.normalize(hidden.float().cpu(), dim=-1))
    print('frozen features',len(inputs),flush=True)
    return torch.cat(vectors), receipt.run(model,tok,native)


def bindings(rows, inputs):
    bound = receipt.bindings()
    for p in (Path(__file__),Path(learning.__file__),ROOT/'spora/research_relation_chain.py',
              ROOT/'spora/research_ttt_ntp.py', ROOT/'spora/chat_template_text.py'):
        # Some older checkout files have mixed line endings. Bind their LF source.
        bound['files'][p.relative_to(ROOT).as_posix()] = audit.digest(p.read_bytes().replace(b'\r\n',b'\n'))
    bound.update(structured_input=False, inputs=audit.digest(audit.canonical([rows,inputs]).encode('utf-8')))
    return bound


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--verify',metavar='SHA256')
    args = cli.parse_args()
    root = args.root
    result, path = root/'result.json', root/'state.pt'
    started = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    rows = cases()
    inputs = list(receipt.prompts(tok,rows,True))
    native = [x for x,r in zip(inputs,rows,strict=True) if r['native']]
    bound = bindings(rows,inputs)
    if args.verify:
        obj = audit.pinned_json(result,args.verify)
        if bound!=obj['bindings'] or audit.sha(path)!=obj['state']:
            raise ValueError('Changed inputs or weights')
        state = torch.load(path,map_location='cpu',weights_only=True)
        vectors = state.pop('vectors')
        events, outputs = obj['events'], obj['outputs']
    else:
        root.mkdir(exist_ok=False)
        vectors, outputs = capture(tok,inputs,native)
        events = simulate(rows)
    scores, weights = evaluate(rows,vectors,events)
    counts = Counter()
    vocab_size = len(tok)
    for _, tokens in zip(native,outputs,strict=True):
        if (not 1<=len(tokens)<=receipt.BUDGET or tok.eos_token_id in tokens[:-1]
                or (len(tokens)<receipt.BUDGET and tokens[-1]!=tok.eos_token_id)
                or any(type(t)!=int or not 0<=t<vocab_size for t in tokens)):
            raise ValueError('Invalid tokens')
        split = receipt.split_output(tok,tokens,True)
        counts[split['status'] if split['ended'] else 'truncated'] += 1
    if args.verify:
        if (obj['results']!=scores or obj['counts']!=counts or state.keys()!=weights.keys()
                or any(not torch.equal(state[k],v) for k,v in weights.items())):
            raise ValueError('Replay drift')
        print('Recomputed all heads and predictions from frozen features. No new inference.')
    else:
        audit.check_files()
        if bound!=bindings(rows,inputs):
            raise ValueError('Changed sources')
        torch.save(dict(vectors=vectors,**weights),path)
        receipt.readout.short.save(result,dict(bindings=bound, state=audit.sha(path), events=events,
            results=scores, counts=counts, outputs=outputs, seconds=time.perf_counter()-started,
            peak=torch.cuda.max_memory_allocated()))
        print(audit.sha(result))
    print(counts)
    for g in ('first','second'):
        print(g,scores[2]['scores'][g])


if __name__ == '__main__':
    main()
