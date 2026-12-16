"""Free continuation from original, static, or currently valid synthetic evidence."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

from scripts import check_spora_roster_corrections as source
from scripts import probe_spora_role_completion as base
from scripts.probe_spora_role_spans import read, save, sha

runner, torch = base.runner, base.torch
PIN = '535fe44cddbc0e07914def23cf31c51de3d60efebc56f87719c95060a02de1c4'
ARMS = ('raw', 'static', 'current')
EMPTY = '未确认'


def question(names, task, record, note):
    header = '名单：'+'和'.join(names)+'。\n原记录：'+record+'。\n'
    entry = '' if note is None else '确认单：'+task+'负责人为'+note+'。\n'
    return header+entry+'问题：当前确认单上的'+task+'负责人是谁？\n答案：'


def plan():
    histories = source.pinned(source.ROOT/'corrections.json', PIN)
    prompts, rows = {}, []
    for (i, r, _), events in zip(source.errors(), histories, strict=True):
        source.verify(r, events)
        book = source.RepairBook.replay(events, source.change)
        original_names = r['names']
        first = original_names[int(r['gold'][-1])]
        task = r['task']
        for step in (3, 4, 6):
            receipt = events[step]['event_hash']
            current = source.review.correction_at(book, 'stage', task, source.DAY, through_hash=receipt)
            visible = book.observation('stage', source.ROSTER, on=source.DAY, through_hash=receipt)
            names = source.json.loads(visible.value)
            expected = first if step == 3 or (step == 6 and r['gold'].startswith('name')) else EMPTY
            active = current.person or EMPTY
            if active != expected:
                raise ValueError('Mismatched current confirmation')
            if step == 3:
                initial = active
            indices = [prompts.setdefault(question(names, task, r['record'], n), len(prompts))
                       for n in (None, initial, active)]
            rows.append(dict(index=i, names=names, expected=expected, original=first,
                             step=step, receipt=receipt, inputs=indices))
    files = [Path(__file__), *(Path(m.__file__) for m in (source, source.review, base, runner, runner.loader))]
    files.extend(runner.loader.MODEL/p for p in ('config.json', 'tokenizer.json', 'tokenizer_config.json'))
    return dict(parent=PIN, model=runner.loader.WEIGHT_SHA, cap=runner.CAP, limit=base.LIMIT,
                prompts=list(prompts), rows=rows, synthetic=True, publishable=False,
                files={p.name: sha(p) for p in files})


def score(text, truncated, names, expected, original):
    answer = text.strip().removesuffix('。')
    prefix = re.split('[，。！？、和：\n]', text.strip(), maxsplit=1)[0]
    return dict(exact=not truncated and answer == expected, prefix=prefix == expected,
                named=prefix in names, original=prefix == original,
                mentions=any(n in text for n in names), truncated=truncated)


def evaluate(protocol, capture, tok):
    if len(capture['tokens']) != len(protocol['prompts']):
        raise ValueError('Incomplete generation')
    answers = [base.first_sentence(tok, seq) for seq in capture['tokens']]
    groups = defaultdict(list)
    for row in protocol['rows']:
        for arm, idx in zip(ARMS, row['inputs'], strict=True):
            text, status = answers[idx]
            key = {3:'confirmed', 4:'withdrawn', 6:'reordered'}[row['step']]
            if row['step'] == 6:
                key += '_expired' if row['expected'] == EMPTY else '_direct'
            groups[key+'_'+arm].append(score(text, status == 'truncated', row['names'],
                                              row['expected'], row['original']))
    return {k: dict(n=len(rows), **{field:sum(r[field] for r in rows) for field in rows[0]})
            for k,rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    protocol, root = plan(), args.root
    tok = base.audit.transformers.AutoTokenizer.from_pretrained(runner.loader.MODEL, local_files_only=True)
    inputs = [tok.encode(s, add_special_tokens=False) for s in protocol['prompts']]
    if any(tok.decode(ids) != s for ids,s in zip(inputs, protocol['prompts'])):
        raise ValueError('Token roundtrip drift')
    protocol['inputs'] = inputs
    output = root/'result.json'
    if args.run:
        root.mkdir(exist_ok=False)
        save(root/'plan.json', protocol)
        if sha(runner.loader.MODEL/'model.safetensors') != protocol['model']:
            raise ValueError('Wrong model')
        model = runner.load_model()
        tokens = []
        for ids in inputs:
            tokens.append(base.generate(model, tok, ids))
            if len(tokens) % 10 == 0 or len(tokens) == len(inputs):
                print('Generated', len(tokens), 'of', len(inputs), flush=True)
        if sha(runner.loader.MODEL/'model.safetensors') != protocol['model']:
            raise ValueError('Changed model')
        save(root/'capture.json', dict(plan=sha(root/'plan.json'), tokens=tokens,
                                       peak=torch.cuda.max_memory_allocated()))
    elif sha(output) != args.verify:
        raise ValueError('Wrong result')
    capture = read(root/'capture.json')
    if (capture['plan'] != sha(root/'plan.json') or protocol != read(root/'plan.json')
            or capture['peak'] > runner.CAP):
        raise ValueError('Changed protocol')
    result = dict(capture=sha(root/'capture.json'), summary=evaluate(protocol, capture, tok))
    if args.run:
        save(output, result)
    elif result != read(output):
        raise ValueError('Generation audit failed')
    print(sha(output), capture['peak'], len(inputs), result['summary'])


if __name__ == '__main__':
    main()
