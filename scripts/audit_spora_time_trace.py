"""Verify frozen native time prefixes, then measure controlled answer preferences."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.capture_spora_time_traces import audit, cases, save
from spora import research_trace_influence as study


def inputs(root, pin, tok):
    capture = audit.pinned_json(root/'capture.json', pin)
    rows = audit.pinned_json(root/'cases.json', capture['cases'])
    if rows != list(cases()) or any(audit.sha(ROOT/p) != h for p,h in capture['sources'].items()):
        raise ValueError('Changed cases or capture code')
    report, finishes = audit.verified_snapshot(root/'generation.sqlite3', tok, expected_head=capture['chain']['head_hash'])
    if report['events'] != capture['chain']['events'] or [f[0] for f in finishes.values()] != capture['turns']:
        raise ValueError('Changed turn inventory')
    plans = []
    for i, (case, (turn, start, finish)) in enumerate(zip(rows, finishes.values(), strict=True)):
        if audit.canonical(start) != audit.canonical(audit.reconstruct(case['request'], [], tok, None)):
            raise ValueError('Source prompt or policy mismatch')
        tokens, = finish['tokens']
        item, = finish['outputs']
        parsed, reason = study.prefix_positions(start['prompt'], tokens, case, tok)
        record = dict(index=i, frame=case['frame'], turn=turn, ended=item['ended'], answered=bool(item['answer']),
                      reason=reason, prefix_length=None if parsed is None else len(parsed[0])-len(start['prompt']), rows=[])
        plans.append((case, start, finish, parsed, record))
    return plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('capture_sha256')
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    start_time = time.perf_counter()
    audit.torch.set_num_threads(2)
    audit.configure_cuda_reduction_precision()
    sources = {str(p.relative_to(ROOT)): audit.sha(p) for p in (Path(__file__), Path(study.__file__))}
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plans = inputs(args.root, args.capture_sha256, tok)
    print('eligible', sum(p[3] is not None for p in plans), 'of', len(plans), flush=True)
    if args.verify_only:
        result = json.loads(args.output.read_text(encoding='utf-8'))
        if result['capture'] != args.capture_sha256 or result['sources'] != sources:
            raise ValueError('Source binding mismatch')
        for (case, _, _, parsed, record), stored in zip(plans, result['cases'], strict=True):
            if record != {**stored, 'rows': []} or bool(stored['rows']) != (parsed is not None):
                raise ValueError('Changed inclusion or record')
            for r in stored['rows']:
                if r['positions'] != [parsed[1][k][1] for k in (('old','new') if r['key']=='old' else ('new','old'))]:
                    raise ValueError('Changed token locations')
                if not r['margins']['clean'] == r['margins']['before'] == r['margins']['same']:
                    raise ValueError('Negative control mismatch')
        if study.summarize(result['cases']) != result['summary']:
            raise ValueError('Invalid summary')
        print('summary and cohort verified', audit.sha(args.output))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    audit.check_files()
    model = audit.transformers.AutoModelForCausalLM.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False, torch_dtype=audit.torch.float16,
        attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    rows, checks = [], []
    for case, start, finish, parsed, record in plans:
        check = audit.check_generation(model, start, finish, full=False)
        if check['mismatch'] is not None:
            raise ValueError('Native generation mismatch')
        checks.append(check)
        if parsed is not None:
            for key in ('old', 'new'):
                for reverse in (False, True):
                    record['rows'].append(study.score(model, tok, case, parsed, key, reverse))
        rows.append(record)
        print('checked', len(rows), 'of', len(plans), flush=True)
    audit.check_files()
    if any(audit.sha(ROOT/p) != h for p,h in sources.items()):
        raise ValueError('Probe changed during scoring')
    summary = study.summarize(rows)
    save(args.output, dict(capture=args.capture_sha256, sources=sources, cases=rows, checks=checks,
         summary=summary, synthetic=True, publishable=False, seconds=time.perf_counter()-start_time,
         peak=audit.torch.cuda.max_memory_allocated()))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
