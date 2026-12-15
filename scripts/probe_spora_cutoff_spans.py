"""Compare date-specific and whole-query reads without changing the frozen model."""
import argparse
from pathlib import Path

from scripts import probe_spora_cutoff_roles as base
from spora import research_clause_intent, research_role_spans

encoder, torch, sha, save, read = base.encoder, base.torch, base.sha, base.save, base.read
DATA = encoder.ROOT/'data/spora-cutoff-spans-v1.json'
OLD = encoder.ROOT/'runs/research/spora-cutoff-roles-v1-20261216/bank/features.pt'
CONTROL = '2c92706faae54e03f137299b272c45daa72506d9d7aed8dfd8c054166e77e141'
# Each position is cutoff, fact, or part of a non-singleton request.
PAIRS = ((0, 1), (1, 0), (2, 2))


def inputs():
    frames = read(DATA)
    if {k: len(v) for k, v in frames.items()} != dict(seed=4, added=4, holdout=8):
        raise ValueError('Changed split')
    rows = []
    for group, triples in frames.items():
        for triple in triples:
            if len(triple) != 3:
                raise ValueError('Missing contrast')
            for label, text in enumerate(triple):
                if text.count('{a}') != 1 or text.count('{b}') != 1 or text.index('{a}') > text.index('{b}'):
                    raise ValueError('Expected two ordered dates')
                rows.append((group, text.format(a='甲日', b='乙日'), label, text))
    rows.extend(('history', *r[1:]) for r in base.inputs())
    if len(set(r[1] for r in rows)) != len(rows):
        raise ValueError('Overlapping questions')
    return rows


def views(text):
    marked, local = [], []
    for focus, other in [('甲日', '乙日'), ('乙日', '甲日')]:
        query = text.replace(focus, '【日期】').replace(other, '日期')
        fragment, = [s for _, _, s in research_role_spans.spans(query) if '【日期】' in s]
        marked.append(query)
        local.append(fragment)
    return dict(whole=[text], marked=marked, local=local)


def prompts(rows):
    return list(dict.fromkeys(s for _, text, _, _ in rows for group in views(text).values() for s in group))


def decode(scores):
    # Only compatible roles can identify a single record. Keep conflicts visible.
    roles = scores.argmax(-1).tolist()
    choices = [PAIRS.index(tuple(p)) if tuple(p) in PAIRS else 2 for p in roles]
    return roles, choices


def summarize(rows, choices, roles=None):
    summary = base.metrics(rows, choices)
    book = base.book_fixture()
    for group, block in summary.items():
        indices = [i for i, row in enumerate(rows) if row[0] == group]
        pred = block['choices']
        block['pairs'] = sum(pred[i:i+2] == [0, 1] for i in range(0, len(pred), 3))
        block['first'] = pred[::3].count(0)
        block['second'] = pred[1::3].count(1)
        block['false_empty'] = 0
        for i, choice in zip(indices, pred, strict=True):
            label = rows[i][2]
            if label == 2 or choice == 2:
                continue
            for cutoff, expected in zip(base.CUTOFFS, base.EXPECTED, strict=True):
                dates = (cutoff, base.FACT) if label == 0 else (base.FACT, cutoff)
                block['false_empty'] += int(expected != 'missing' and base.lookup(book, dates, choice) == 'missing')
        if roles is not None:
            p = block['roles'] = [roles[i] for i in indices]
            block['conflicts'] = sum(tuple(pair) not in PAIRS for pair in p)
            block['strict'] = sum(tuple(pair) == PAIRS[i % 3] for i, pair in enumerate(p))
            block['strict_triples'] = sum(tuple(map(tuple, p[i:i+3])) == PAIRS for i in range(0, len(p), 3))
    return summary


def evaluate(rows, bank):
    if list(bank) != prompts(rows):
        raise ValueError('Feature mismatch')
    result = {'rule': summarize(rows, [None]*len(rows))}
    for mode in ('whole', 'marked', 'local'):
        texts = [views(text)[mode] for _, text, _, _ in rows]
        matrix = torch.stack([torch.stack([bank[s] for s in group]) for group in texts])
        if not torch.isfinite(matrix).all():
            raise ValueError('Invalid features')
        arm = result[mode] = {}
        for stage, active in [('seed', ('seed',)), ('updated', ('seed', 'added')), ('withdrawn', ('seed',))]:
            keep = [i for i, row in enumerate(rows) if row[0] in active]
            labels = [rows[i][2] for i in keep]
            if mode != 'whole':
                labels = [v for label in labels for v in PAIRS[label]]
            head = base.owner.fit_roles(matrix[keep].flatten(0, 1), labels)
            scores = matrix @ head
            if mode == 'whole':
                roles, choices = None, scores[:, 0].argmax(-1).tolist()
            else:
                roles, choices = decode(scores)
            arm[stage] = dict(weights=base.digest(head.numpy().tobytes()),
                              metrics=summarize(rows, choices, roles))
        if arm['seed'] != arm['withdrawn']:
            raise ValueError('Rollback drift')
    return result


def plan():
    if sha(OLD) != CONTROL:
        raise ValueError('Changed reference')
    files = [DATA, Path(__file__), Path(base.__file__), Path(research_role_spans.__file__),
             Path(research_clause_intent.__file__)]
    parent = base.plan()
    return dict(files={p.name: sha(p) for p in files}, dependencies=parent['files'], model=parent['model'],
                control=CONTROL, view=parent['view'], synthetic=True,
                decision='Fixed 12+12 examples. Local is primary. Compare whole, marked and parser. '
                         'Require all 8 held and 14 historical triples strictly correct before generation.')


def encode(rows, spec, path):
    reference = torch.load(OLD, map_location='cpu', weights_only=True)
    if list(reference) != [r[1] for r in rows if r[0] == 'history']:
        raise ValueError('Changed controls')
    texts = prompts(rows)
    features = encoder.encode(dict(queries=[(s, None) for s in texts]), reference)
    if plan() != spec or sha(encoder.loader.MODEL/'model.safetensors') != spec['model']:
        raise ValueError('Changed sources')
    with path.open('xb') as stream:
        torch.save({s: v.clone() for s, v in zip(texts, features[:, encoder.CONTROL], strict=True)}, stream)
    return dict(features=sha(path), checked=len(reference), unique=len(texts), peak=torch.cuda.max_memory_allocated())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--run')
    action.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    spec, rows = plan(), inputs()
    root = args.root
    protocol, path, output = root/'plan.json', root/'features.pt', root/'result.json'
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(protocol, spec)
        print('Plan', sha(protocol), 'unique', len(prompts(rows)))
        return
    if read(protocol) != spec:
        raise ValueError('Plan drift')
    if args.run:
        if sha(protocol) != args.run or path.exists() or output.exists():
            raise ValueError('Fresh matching plan required')
        manifest = encode(rows, spec, path)
    else:
        if sha(output) != args.verify:
            raise ValueError('Changed result')
        manifest = read(output)['manifest']
        if sha(path) != manifest['features']:
            raise ValueError('Changed feature bank')
    bank = torch.load(path, map_location='cpu', weights_only=True)
    result = dict(plan=sha(protocol), manifest=manifest, results=evaluate(rows, bank))
    if args.verify:
        if result != read(output):
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output), manifest)
    for name, arm in result['results'].items():
        stages = {'fixed': dict(metrics=arm)} if name == 'rule' else arm
        for stage, trial in stages.items():
            print(name, stage, {s: (b['correct'], b['triples']) for s, b in trial['metrics'].items()})


if __name__ == '__main__':
    main()
