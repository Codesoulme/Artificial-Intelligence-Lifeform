"""Replay one natural step against paired archives; do not inject a delimiter."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts import history_preflight


def check_step(row, prediction, trace):
    if (prediction != row['prediction'] or trace['steps'] != 1
            or trace['tokens'] != row['tokens'][:1]
            or any(trace[k] != row[k] for k in ('prompt', 'logits'))):
        raise ValueError('First step changed')
    for site, saved in zip(trace['sites'], row['sites'], strict=True):
        if any(site[k] != saved[k] for k in ('bank', 'address', 'read', 'residual', 'norm')):
            raise ValueError('Reader changed')


def replay(probe, chat, row, boundary):
    args, expected, prediction = probe.prepare(chat, row)
    trace, (probs, _) = probe.capture(chat, row['question'], args, expected, limit=1)
    check_step(row, prediction, trace)
    return boundary_stats(probs, boundary, trace['tokens'][0])


def boundary_stats(probs, boundary, first):
    if int(probs.argmax()) != first:
        raise ValueError('First token is not the raw greedy choice')
    p = probs[boundary]
    return dict(probability=float(p), rank=1 + int((probs > p).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--original', nargs=2, type=Path, required=True)
    parser.add_argument('--crossed', nargs=2, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    history_preflight.run()
    from scripts import score_spora_history_intervention as score
    probe = score.probe
    files = [path.read_bytes() for path in args.original + args.crossed]
    runs = [json.loads(data) for data in files]
    tok = score.verified_tokenizer()
    original = score.verify_pair(*runs[:2], tok)
    crossed = score.verify_pair(*runs[2:], tok, crossed=True)
    boundary, = tok.encode('</think>', add_special_tokens=False)
    del tok
    chat = probe.load_frozen()
    if chat.tokenizer.encode('</think>', add_special_tokens=False) != [boundary]:
        raise ValueError('Boundary mismatch')
    with probe.torch.inference_mode():
        off = {r['question']: replay(probe, chat, r, boundary)
               for r in original if r['arm'] == 'off'}
        rows = []
        for row in crossed:
            q = row['question']
            result = replay(probe, chat, row, boundary)
            rows.append(dict(question=q, varied=row['varied'], arm=row['arm'],
                             target=probe.VALUE_WORDS[row['expected']], **result,
                             delta=result['probability'] - off[q]['probability']))
            probe.progress(f'replayed {len(rows)}')
    report = dict(sha256=[sha256(data).hexdigest() for data in files], off=off, rows=rows,
                  peak=probe.torch.cuda.max_memory_allocated(),
                  reserved=probe.torch.cuda.max_memory_reserved())
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False, ensure_ascii=False)


if __name__ == '__main__':
    main()
