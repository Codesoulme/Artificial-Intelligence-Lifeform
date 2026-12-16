"""Separate each date's temporal role from the query's evidence intent."""
import argparse
from pathlib import Path

from scripts import audit_spora_cutoff_boundaries as boundary

spans = boundary.trial
torch, sha, read, save = spans.torch, spans.sha, spans.read, spans.save
DATA = spans.encoder.ROOT/'data/spora-temporal-factorization-v2.json'
SOURCE = spans.encoder.ROOT/'runs/research/spora-temporal-factorization-v7-20261216'
PIN = '886210a5018efdf23ec6f9854c691514d764bc730dfc605b94cae1d65ba19f23'
BOUNDARY = spans.encoder.ROOT/'runs/research/spora-cutoff-boundaries-v1-20261216'
BOUNDARY_PIN = '2e221bcabb96020014d6283d6a5d1b7fbe83551484a8b11a38b2773144f6ec92'
ROLES = ((0, 1), (1, 0), (1, 1), (0, 0))
INTENTS = (0, 0, 1, 2)
# The last pair in the legacy fixture asks twice about the same date order.
CORRECTION = '按{b}日终那份参观册，{a}接待了几位来客？'


def classify(x, labels, keep, classes, centered):
    training = x[keep].reshape(-1, x.size(-1))
    y = torch.tensor([labels[i] for i in keep]).flatten()
    if len(y) != len(training) or set(y.tolist()) != set(range(classes)):
        raise ValueError('Incomplete training labels')
    center = training.mean(0) if centered else torch.zeros_like(training[0])
    features = x - center
    if not torch.isfinite(features).all() or (features.norm(dim=-1) < 1e-6).any():
        raise ValueError('Invalid representation')
    if centered:
        features = torch.nn.functional.normalize(features, dim=-1)
    train = torch.nn.functional.normalize((training-center).float(), dim=-1)
    target = torch.nn.functional.one_hot(y, classes).float()
    head = train.T @ torch.linalg.solve(train @ train.T + .1*torch.eye(len(y)), target)
    return (features @ head).argmax(-1).tolist(), dict(
        center=spans.base.digest(center.numpy().tobytes()), weights=spans.base.digest(head.numpy().tobytes()))


def inputs():
    data = read(DATA)
    if {k: len(v) * 4 for k, v in data.items()} != {'seed': 12, 'added': 12, 'holdout': 24}:
        raise ValueError('Unexpected split sizes')
    rows = []
    # 0 = evidence cutoff, 1 = fact date; intent 0/1/2 = single fact/dual facts/dual snapshots.
    for group, templates in data.items():
        expected = 12 if group != 'holdout' else 24
        for scenario in templates:
            if len(scenario) != 4:
                raise ValueError('Each scenario needs single-fact, reversed, dual-fact and dual-snapshot queries')
            for variant, template in enumerate(scenario):
                if template.count('{a}') != 1 or template.count('{b}') != 1:
                    raise ValueError('Each prompt must contain both dates once')
                text = template.format(a='甲日', b='乙日')
                role = ROLES[1] if template == CORRECTION else ROLES[variant]
                rows.append((group, text, role, INTENTS[variant], template, variant))
        if sum(r[0] == group for r in rows) != expected:
            raise ValueError('Missing split prompts')
    if sum(r[4] == CORRECTION for r in rows) != 1 or len(set(r[1] for r in rows)) != len(rows):
        raise ValueError('Changed legacy questions')
    return rows


def regressions():
    rows = []
    counts = {}
    for split, text, label, pattern in boundary.inputs():
        group = split if split in ('joined', 'split') else 'history'
        i = counts.get(group, 0)
        counts[group] = i + 1
        # The first 16 triples alternate fact and snapshot comparisons. The older
        # 14 triples contain only two-fact questions (including a date interval).
        snapshot = (group != 'history' or i < 48) and (i//3) % 2 == 1
        kind = 3 if label == 2 and snapshot else label
        rows.append((group, text, ROLES[kind], INTENTS[kind], pattern, label))
    return rows


def prompts(rows):
    return list(dict.fromkeys(s for _, text, *_ in rows for group in spans.views(text).values() for s in group))


def dataset(rows, bank):
    local, whole, role, intent = [], [], [], []
    for _, text, date_roles, query_intent, _, _ in rows:
        focus = spans.views(text)
        local.append(torch.stack([bank[s] for s in focus['local']]))
        whole.append(bank[text])
        role.append(tuple(date_roles))
        intent.append(query_intent)
    return torch.stack(local), torch.stack(whole), role, intent


FACT, OTHER = '2026-05-02', '2026-05-03'
EARLY, LATE = '2026-05-05', '2026-05-07'
CASES = {
    (0, 1): ((EARLY, FACT), ('initial',)),
    (1, 0): ((FACT, EARLY), ('initial',)),
    (1, 1): ((FACT, OTHER), ('revision', 'other')),
    (0, 0): ((EARLY, LATE), ('initial', 'revision')),
}


def fixture():
    book = spans.base.book_fixture()
    book.submit('other', 'x', 'count', LATE, effective=OTHER, value='31',
                action='report', source='user_statement')
    return book


def evidence(book, dates, roles, intent):
    # The person, field, comparison subject day and current receipt are supplied.
    def get(on, cutoff):
        row = book.observation('x', 'count', on=on, known_by=cutoff,
                               through_hash=book.ledger.ledger_head_hash)
        return row.event if row else None

    if intent == 0 and roles in ROLES[:2]:
        return (get(dates[roles.index(1)], dates[roles.index(0)]),)
    if intent == 1 and roles == (1, 1):
        return tuple(get(day, LATE) for day in dates)
    if intent == 2 and roles == (0, 0):
        return tuple(get(FACT, day) for day in dates)
    return ()


def metric(rows, role_pred, intent_pred):
    result = {}
    book = fixture()
    if len(role_pred) != len(rows) or len(intent_pred) != len(rows):
        raise ValueError('Unaligned predictions')
    for group in dict.fromkeys(row[0] for row in rows):
        indices = [i for i, row in enumerate(rows) if row[0] == group]
        roles = [tuple(role_pred[i]) for i in indices]
        intents = [intent_pred[i] for i in indices]
        width = 3 if group in ('history', 'joined', 'split') else 4
        if [rows[i][5] for i in indices] != list(range(width)) * (len(indices)//width):
            raise ValueError('Unpaired questions')
        right, selected, final = [], [], []
        matrix = [[0]*3 for _ in range(3)]
        for i, pair, intent in zip(indices, roles, intents, strict=True):
            target, kind = rows[i][2:4]
            dates, expected = CASES[target]
            actual = evidence(book, dates, pair, intent)
            matrix[kind][intent] += 1
            right.append(pair == target)
            selected.append(list(actual))
            final.append(intent == kind and pair == target and actual == expected)
        result[group] = dict(role_exact=sum(right), total=len(indices), confusion=matrix,
                             intent_correct=sum(matrix[k][k] for k in range(3)),
                             final_correct=sum(final), conflicts=selected.count([]),
                             false_empty=sum(None in v for v in selected),
                             complete_templates=sum(all(final[j:j+width]) for j in range(0, len(final), width)),
                             roles=[list(v) for v in roles], intent=intents, selected=selected, final=final)
    return result


def evaluate(rows, bank):
    local, whole, role, intent = dataset(rows, bank)
    summary = {name: {} for name in ('raw', 'intent_centered', 'both_centered')}
    for mode in ('seed', 'updated', 'withdrawn'):
        active = ('seed', 'added') if mode == 'updated' else ('seed',)
        keep = [i for i, row in enumerate(rows) if row[0] in active]
        roles = [classify(local, role, keep, 2, flag) for flag in (False, True)]
        intents = [classify(whole, intent, keep, 3, flag) for flag in (False, True)]
        for name, arm in summary.items():
            rp, rh = roles[name == 'both_centered']
            ip, ih = intents[name != 'raw']
            arm[mode] = dict(role=rh, intent=ih, metrics=metric(rows, rp, ip))
    if any(arm['withdrawn'] != arm['seed'] for arm in summary.values()):
        raise ValueError('Rollback drift')
    return summary


def plan():
    old = read(SOURCE/'plan.json')
    if (sha(SOURCE/'result.json') != PIN or sha(SOURCE/'plan.json') != read(SOURCE/'result.json')['plan']
            or old['dataset'] != sha(DATA) or old['feature_source'] != sha(SOURCE/'features.pt')
            or old['parent'] != boundary.PIN or old['model'] != spans.encoder.loader.WEIGHT_SHA
            or sha(BOUNDARY/'result.json') != BOUNDARY_PIN or read(BOUNDARY/'plan.json') != boundary.plan()
            or sha(BOUNDARY/'plan.json') != read(BOUNDARY/'result.json')['plan']
            or sha(BOUNDARY/'features.pt') != read(BOUNDARY/'result.json')['manifest']['features']):
        raise ValueError('Changed experiment inputs')
    return dict(parent=PIN, boundary=BOUNDARY_PIN, dataset=sha(DATA), features=old['feature_source'],
                threads=torch.get_num_threads(),
                script=sha(Path(__file__)), model=old['model'], synthetic=True,
                decision='Retrospective only. Same ridge and views. Compare raw, intent centering and both. '
                         'Fit means on active examples only. No changes to generation.')


def load_bank(rows):
    bank = {}
    for root in (SOURCE, boundary.SOURCE, BOUNDARY):
        new = torch.load(root/'features.pt', map_location='cpu', weights_only=True)
        if any(not torch.equal(new[s], bank[s]) for s in bank.keys() & new.keys()):
            raise ValueError('Conflicting feature sources')
        bank.update(new)
    if set(prompts(rows)) != set(bank):
        raise ValueError('Feature coverage mismatch')
    return bank


def check_parent(results):
    for stage, previous in read(SOURCE/'result.json')['results'].items():
        current = results['raw'][stage]
        for key in ('role', 'intent'):
            if previous[key+'_weights'] != current[key]['weights']:
                raise ValueError('Raw classifier drift')
        for group, old in previous['metrics'].items():
            if any(old[k] != current['metrics'][group][k] for k in ('roles', 'intent')):
                raise ValueError('Original decisions changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--run')
    group.add_argument('--verify')
    args = parser.parse_args()
    # Reproduce the parent's reduction order before comparing coefficient hashes.
    torch.set_num_threads(6)
    rows = inputs() + regressions()
    binding = plan()
    root = args.root
    spec, output = root/'plan.json', root/'result.json'
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec))
        return
    if read(spec) != binding:
        raise ValueError('Plan drift')
    if args.run:
        if args.run != sha(spec) or output.exists():
            raise ValueError('Fresh matching plan required')
    elif sha(output) != args.verify:
        raise ValueError('Changed result')
    result = dict(plan=sha(spec), results=evaluate(rows, load_bank(rows)))
    check_parent(result['results'])
    if args.verify:
        if result != read(output):
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output))
    for name, arm in result['results'].items():
        for stage in ('seed', 'updated'):
            print(name, stage, {k: (v['role_exact'], v['intent_correct'], v['final_correct'],
                                   v['complete_templates']) for k, v in arm[stage]['metrics'].items()})


if __name__ == '__main__':
    main()
