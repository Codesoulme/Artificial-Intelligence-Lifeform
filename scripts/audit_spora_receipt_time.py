"""Synthetic point-in-time retrieval and paired frozen-backbone expression audit."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_time_readout as readout
from spora.generation_trace import split_output
from spora.research_bitemporal_repair import RepairBook

audit, torch = readout.audit, readout.torch
DAYS = ('2026-01-30', '2026-01-31')
WHEN = ('昨天', '今天')
CASES = (
    ('小卓', '领用的工牌', ('8','3','6'), ('松石','竹青','湖蓝')),
    ('小夏', '选用的箱子', ('2','9','5'), ('月白','金砂','银灰')),
)
BUDGET = 256


def distinct(*_):
    # Fixture identifiers are explicitly distinct, not inferred from natural dialogue.
    return 'change'


def requests(name, field, values, order):
    def report(i, value):
        return dict(entity=name, field=field, effective=DAYS[i], value=value,
                    observed=DAYS[1], action='report', source='user_statement')
    return [(f'fact-{i}', report(i, values[i])) for i in order]+[
        ('correction', report(1, values[2])),
        ('undo', dict(entity=name, field=field, observed=DAYS[1], action='withdraw',
                      source='user_undo', target='correction'))]


def inspect(book, name, field, values, order):
    events = book.ledger.ledger_events
    pins = [event['event_hash'] for event in events]
    states = []
    for pin in pins:
        rows = [book.observation(name, field, on=day, through_hash=pin) for day in DAYS]
        states.append([r.value if r and r.admitted else None for r in rows])
        if book.history(name, field, known_by=DAYS[0], through_hash=pin):
            raise ValueError('Earlier day sees later knowledge')
    expected = [[v if i == order[0] else None for i, v in enumerate(values[:2])],
                list(values[:2]), [values[0],values[2]], [values[0],None]]
    if states != expected:
        raise ValueError('Wrong exact-day view')
    return pins[1], states


def prepare(ledgers=None):
    history, plans = [], []
    for name, field, numbers, codes in CASES:
        for kind, values in [('numeric',numbers), ('word',codes)]:
            def statement(i, value):
                return f'{WHEN[i]}{name}{field}编号是“{value}”。'
            for mode, order in [('forward',(0,1)), ('reverse',(1,0))]:
                sequence = requests(name, field, values, order)
                if ledgers is None:
                    book = RepairBook(distinct)
                    for event, request in sequence:
                        book.submit(event, **request)
                else:
                    book = RepairBook.replay(ledgers[len(history)], distinct, mode='full')
                    expected = RepairBook(distinct, mode='full')
                    for event, request in sequence:
                        expected.submit(event, **request)
                    for a,b in zip(book.ledger.ledger_events, expected.ledger.ledger_events, strict=True):
                        if a['event_id'] != b['event_id'] or audit.canonical(a['payload']) != audit.canonical(b['payload']):
                            raise ValueError('Changed fixture')
                pin, states = inspect(book, name, field, values, order)
                history.append(book.ledger.ledger_events)
                for i in (0,1):
                    query = f'{WHEN[i]}{name}{field}编号是什么？'
                    shared = dict(name=name, kind=kind, day=i, values=list(values), through_hash=pin)
                    facts = ''.join(statement(j, states[1][j]) for j in order)
                    plans.append(dict(**shared, mode=mode, question=facts+query))
                    if mode == 'forward':
                        # Both orders retrieve the same exact fact. Do not count it twice.
                        plans.append(dict(**shared, mode='selected', question=statement(i,states[1][i])+query))
    if ledgers is not None and len(history) != len(ledgers):
        raise ValueError('Unexpected histories')
    plans.sort(key=lambda s: s['mode'])
    if len({s['question'] for s in plans}) != 24:
        raise ValueError('Unexpected duplicate questions')
    return history, plans


def prompts(tok, plans, native):
    for spec in plans:
        request = dict(question=spec['question'], mode='off', reset=True, budget=BUDGET, record_experience=False)
        ids = audit.reconstruct(request, [], tok, None)['prompt']
        yield ids if native else ids+tok.encode('</think>\n\n', add_special_tokens=False)


@torch.inference_mode()
def run(model, tok, inputs):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    outputs = []
    for offset in range(0,len(inputs),8):
        ids, mask = readout.batch(inputs[offset:offset+8], pad, model.device)
        result = model.generate(input_ids=ids, attention_mask=mask, pad_token_id=pad,
                                eos_token_id=tok.eos_token_id, max_new_tokens=BUDGET,
                                do_sample=False, num_beams=1, repetition_penalty=1.)
        for generated in result[:,ids.shape[1]:].tolist():
            if tok.eos_token_id in generated:
                stop = generated.index(tok.eos_token_id)+1
                if any(v != pad for v in generated[stop:]):
                    raise ValueError('Unexpected padding')
                generated = generated[:stop]
            outputs.append(generated)
        print('generated', len(outputs), 'of', len(inputs), flush=True)
    return outputs


def classify(spec, output):
    if not output['ended']:
        return 'truncated'
    text = output['answer']
    if output['status'] not in ('observed','runtime_closed') or '<think>' in text or '</think>' in text:
        return 'boundary'
    values = spec['values']
    found = set(re.findall(r'\d+', text)) if spec['kind']=='numeric' else {v for v in values if v in text}
    if not found:
        return 'absent'
    if len(found) != 1 or re.search(r'[不没未否非？?]|可能|也许', text) or WHEN[1-spec['day']] in text:
        return 'ambiguous'
    if values[spec['day']] in found:
        return 'target'
    return 'opposite' if values[1-spec['day']] in found else 'other'


def summarize(tok, plans, outputs):
    counts = defaultdict(Counter)
    pairs = defaultdict(list)
    size = len(tok)
    if set(outputs) != {'native','closed'}:
        raise ValueError('Missing condition')
    for condition, rows in outputs.items():
        for spec, tokens in zip(plans, rows, strict=True):
            if (not 1 <= len(tokens) <= BUDGET or tok.eos_token_id in tokens[:-1]
                    or (len(tokens)<BUDGET and tokens[-1] != tok.eos_token_id)
                    or any(type(t) is not int or not 0 <= t < size for t in tokens)):
                raise ValueError('Invalid generation')
            result = split_output(tok, tokens, condition=='native')
            key = condition+'_'+('selected' if spec['mode']=='selected' else 'both')+'_'+spec['kind']
            label = classify(spec,result)
            counts[key].update(['total',label])
            counts[key]['tokens'] += len(tokens)
            pairs[key,spec['name']].append(label=='target')
    for (key,_), group in pairs.items():
        counts[key]['complete'] += int(all(group))
    return dict(counts)


def bindings():
    paths = (Path(__file__),Path(readout.__file__),Path(audit.__file__),ROOT/'spora/generation_trace.py',
             ROOT/'spora/research_bitemporal_repair.py',ROOT/'spora/research_revision_ledger.py',
             ROOT/'spora/research_revision_state.py',ROOT/'spora/research_version_timeline.py')
    return dict(synthetic=True, publishable=False, structured_input=True, date_supplied=True,
                capture='returned_sequences', model=audit.WEIGHT_SHA, budget=BUDGET,
                files={p.relative_to(ROOT).as_posix():audit.sha(p) for p in paths})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify', metavar='SHA256')
    args = parser.parse_args()
    if not args.verify and args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    bound = bindings()
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    if args.verify:
        obj = audit.pinned_json(args.output,args.verify)
        ledgers, plans = prepare(obj['ledgers'])
    else:
        ledgers, plans = prepare()
    inputs = {k:list(prompts(tok, plans, k=='native')) for k in ('closed','native')}
    digest = audit.digest(audit.canonical([plans,inputs]).encode('utf-8'))
    if args.verify:
        if (audit.canonical(bound) != audit.canonical(obj['bindings']) or digest != obj['input_digest']
                or audit.canonical(summarize(tok,plans,obj['outputs'])) != audit.canonical(obj['summary'])):
            raise ValueError('Changed inputs or summary')
        print('Verified replay, inputs, decoded outputs and summary. No new inference.')
    else:
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        outputs = {}
        for name, ids in inputs.items():
            print(name, flush=True)
            outputs[name] = run(model,tok,ids)
        audit.check_files()
        if bindings() != bound:
            raise ValueError('Sources changed')
        obj = dict(bindings=bound, input_digest=digest, ledgers=ledgers, outputs=outputs,
                   summary=summarize(tok,plans,outputs), seconds=time.perf_counter()-started,
                   peak=torch.cuda.max_memory_allocated())
        readout.short.save(args.output,obj)
        print(audit.sha(args.output))
    print(json.dumps(obj['summary']))


if __name__ == '__main__':
    main()
