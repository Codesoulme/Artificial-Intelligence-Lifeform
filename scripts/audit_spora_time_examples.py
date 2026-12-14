"""Post-hoc, paired single-prompt replay of three synthetic time failures."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_time_readout as probe
from spora.generation_trace import split_output

audit, torch = probe.audit, probe.torch
SECOND = ROOT/'runs/research/spora-time-readout-v1-20261214.json'
SECOND_PIN = 'feb4194f3a7b4f732e0c0909ec97a7564df09d50f9142bb84e20ab35efd2b59a'
PAIRS = ((63,65), (50,52), (87,89))


def cases(tok):
    first = audit.pinned_json(probe.PREVIOUS, probe.PIN)
    second = audit.pinned_json(SECOND, SECOND_PIN)
    if second['bindings']['previous'] != probe.PIN:
        raise ValueError('Changed parent')
    for pair in PAIRS:
        a, b = (first['rows'][i]['spec'] for i in pair)
        facts, query = a['question'].split('。')
        if (b['question'] != '，'.join(facts.split('，')[::-1])+'。'+query
                or a['values'] != b['values'] or a['key'] != b['key']):
            raise ValueError('Not a matched pair')
        for index in pair:
            row = first['rows'][index]
            s = row['spec']
            req = dict(question=s['question'], mode='off', reset=True, budget=512, record_experience=False)
            start = audit.reconstruct(req, [], tok, None)
            closed = start['prompt']+tok.encode('</think>\n\n', add_special_tokens=False)
            if s['inserted'] or closed != s['ids']:
                raise ValueError('Not a direct question')
            expected = row['output']['tokens']+second['rows'][index]['tail']
            yield index, start, closed, expected


@torch.inference_mode()
def generate(model, prompt, options):
    ids = torch.tensor([prompt], device=model.device)
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **options)
    return output[0, len(prompt):].tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    audit.configure_cuda_reduction_precision()
    audit.check_files()
    sources = {p.name:audit.sha(p) for p in (Path(__file__),Path(probe.__file__),Path(audit.__file__))}
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plans = list(cases(tok))
    model = audit.transformers.AutoModelForCausalLM.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
        attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    rows = []
    for index, start, closed, expected in plans:
        options = dict(start['context']['options'], max_new_tokens=probe.short.LIMIT+probe.EXTRA)
        actual = generate(model, closed, options)
        row = dict(index=index, tokens=actual, mismatch=audit.first_difference(expected, actual))
        rows.append(row)
        print('single', index, len(actual), 'first difference', row['mismatch'], flush=True)
    for row, (index, start, _, _) in zip(rows, plans, strict=True):
        if index not in PAIRS[0]:
            continue
        raw = generate(model, start['prompt'], start['context']['options'])
        parsed = split_output(tok, raw, True)
        row['native'] = dict(tokens=raw, capture='returned_sequences', status=parsed['status'],
                             ended=parsed['ended'], boundary=parsed['boundary'], answer=parsed['answer'])
        print('open', index, len(raw), parsed['status'], parsed['ended'], flush=True)
    audit.check_files()
    if any(audit.sha(ROOT/'scripts'/p) != h for p,h in sources.items()):
        raise ValueError('Source changed')
    probe.short.save(args.output, dict(model=audit.WEIGHT_SHA, previous=SECOND_PIN, sources=sources,
        rows=rows, synthetic=True, posthoc=True, publishable=False, seconds=time.perf_counter()-started))
    print(audit.sha(args.output))


if __name__ == '__main__':
    main()
