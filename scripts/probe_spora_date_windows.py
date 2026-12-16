"""Test local date windows under corrections, absence and future-only changes."""
import argparse
import json
from pathlib import Path

from scripts import audit_spora_temporal_contrasts as parent
from spora import research_date_windows as views
from spora.research_bitemporal_repair import RepairBook

trial, torch, read, save, sha = parent.trial, parent.torch, parent.read, parent.save, parent.sha
ROOT = parent.encoder.ROOT
DATA = ROOT/'data/spora-date-windows-v1.json'
SOURCE = ROOT/'runs/research/spora-temporal-contrasts-v1-20261216'
PIN = '362537d1a15ec65b164ebcb0d936fb096fe470934accc71f838e34f5864430f5'
FRESH = ('new_plain', 'new_comma')


def fresh():
    frames = read(DATA)
    rows = []
    for group in FRESH:
        for cutoff, fact, two_days, snapshots in frames:
            patterns = (cutoff+'，'+fact.replace('{d}', '{e}'), fact+'，'+cutoff.replace('{d}', '{e}'),
                        two_days, snapshots)
            for j, pattern in enumerate(patterns):
                if (pattern.count('，') != 1 or pattern.count('{d}') != 1 or pattern.count('{e}') != 1
                        or pattern.index('{d}') > pattern.index('{e}')):
                    raise ValueError('Invalid contrast')
                if group == FRESH[0]:
                    pattern = pattern.replace('，', '')
                pattern = pattern.format(d='{a}', e='{b}') + '。'
                rows.append((group, pattern.format(a='甲日', b='乙日'), trial.ROLES[j], trial.INTENTS[j], pattern, j))
    if len(rows) != 64 or len({r[1] for r in rows}) != len(rows):
        raise ValueError('Incomplete date contrasts')
    return rows


def histories():
    # Change every later report while keeping the particular query's past intact.
    books = []
    for suffix, value, extra in [('', '18', '31'), ('-alternate', '42', '56'), ('-all', '67', '78')]:
        book = RepairBook(lambda *_: 'change')
        first = ('initial-all', '29') if suffix == '-all' else ('initial', '27')
        for key, on, known, number in [(first[0], trial.FACT, '2026-05-04', first[1]),
                                       ('revision'+suffix, trial.FACT, '2026-05-06', value),
                                       ('other'+suffix, trial.OTHER, trial.LATE, extra)]:
            book.submit(key, 'x', 'count', known, effective=on, value=number,
                        action='report', source='user_statement')
        book.submit('withdraw'+suffix, 'x', 'count', '2026-05-08', target='revision'+suffix,
                    action='withdraw', source='user_undo')
        books.append(book)
    return books


def checks(target):
    # Independent ordered event expectations. Do not give them to the reader.
    if target in trial.ROLES[:2]:
        for when, expected in [(trial.OTHER, None), (trial.EARLY, 'initial'),
                               (trial.LATE, 'revision'), ('2026-05-09', None)]:
            dates = (when, trial.FACT) if target[0] == 0 else (trial.FACT, when)
            yield dates, (expected,), when <= trial.EARLY
    elif target == (1, 1):
        yield (trial.FACT, trial.OTHER), ('revision', 'other'), False
        yield (trial.FACT, '2026-05-01'), ('revision', None), False
    elif target == (0, 0):
        yield (trial.OTHER, trial.EARLY), (None, 'initial'), True
        yield (trial.EARLY, trial.LATE), ('initial', 'revision'), False
    else:
        raise ValueError('Unknown calendar case')


def audit(blocks):
    current, after_initial, before_initial = histories()
    result = {}
    for group in FRESH:
        block = blocks[group]
        stats = dict(checked=0, correct=0, gaps=0, gaps_correct=0, unresolved=0, wrong_empty=0,
                     early=0, future_sensitive=0, complete=[], reads=[])
        for j, (prediction, intent) in enumerate(zip(block['roles'], block['intent'], strict=True)):
            target, pair = trial.ROLES[j % 4], tuple(prediction)
            correct, reads = True, []
            for dates, expected, early in checks(target):
                got = trial.evidence(current, dates, pair, intent)
                match = pair == target and intent == trial.INTENTS[j % 4] and got == expected
                correct &= match
                stats['checked'] += 1
                stats['correct'] += int(match)
                stats['gaps'] += int(None in expected)
                stats['gaps_correct'] += int(None in expected and match)
                stats['unresolved'] += int(not got)
                stats['wrong_empty'] += int(None in got and None not in expected)
                if early:
                    stats['early'] += 1
                    altered = before_initial if max(dates) == trial.OTHER else after_initial
                    stats['future_sensitive'] += int(got != trial.evidence(altered, dates, pair, intent))
                reads.append(list(got))
            stats['complete'].append(correct)
            stats['reads'].append(reads)
        result[group] = stats
    result['paired'] = parent.paired(*(result[g]['complete'] for g in FRESH))
    return result


def evaluate(rows, bank):
    local, whole, roles, intent = trial.dataset(rows, bank)
    texts = [r[1] for r in rows]
    window = torch.stack([torch.stack([bank[s] for s in views.windows(t)]) for t in texts])
    old = read(parent.SOURCE/'result.json')['results']['both_centered']
    contrast = read(SOURCE/'result.json')['results']['both_centered']
    result = {key: {} for key in ('clause', 'lexical', 'window')}
    for stage in ('seed', 'updated', 'withdrawn'):
        active = ('seed', 'added') if stage == 'updated' else ('seed',)
        keep = [i for i, row in enumerate(rows) if row[0] in active]
        ip, ih = trial.classify(whole, intent, keep, 3, True)
        if ih != old[stage]['intent']:
            raise ValueError('Intent head changed')
        lexical, vocab = views.lexical_features(texts, keep)
        for name, x in [('clause', local), ('lexical', lexical), ('window', window)]:
            rp, rh = trial.classify(x, roles, keep, 2, True)
            metrics = trial.metric(rows, rp, ip)
            if name == 'clause':
                reference = dict(old[stage]['metrics'])
                reference.update({g: contrast[stage]['joint'][g] for g in parent.GROUPS})
                if rh != old[stage]['role'] or any(metrics[g] != v for g, v in reference.items()):
                    raise ValueError('Historical predictions changed')
            if name == 'lexical':
                rh['vocabulary'] = trial.spans.base.digest(json.dumps(vocab).encode())
            result[name][stage] = dict(role=rh, intent=ih, metrics=metrics, calendar=audit(metrics))
    if any(arm['withdrawn'] != arm['seed'] for arm in result.values()):
        raise ValueError('Rollback drift')
    return result


def plan():
    if (sha(SOURCE/'result.json') != PIN or read(SOURCE/'result.json')['manifest'] != sha(SOURCE/'manifest.json')
            or read(SOURCE/'manifest.json')['features'] != sha(SOURCE/'features.pt')
            or read(SOURCE/'manifest.json')['plan'] != sha(SOURCE/'plan.json')
            or read(SOURCE/'plan.json') != parent.plan()):
        raise ValueError('Changed parent study')
    return dict(parent=PIN, script=sha(Path(__file__)), module=sha(Path(views.__file__)), data=sha(DATA),
                synthetic=True, decision='Primary: fixed -4/+6 DeepSeek windows, unchanged centered intent. '
                'Compare parent and lexical ridge. Require every new pair, zero future sensitivity and '
                'no historical losses for generation. No tuning on new questions.')


def prepare_inputs():
    rows = trial.inputs() + trial.regressions()
    bank = trial.load_bank(rows)
    bank.update(torch.load(SOURCE/'features.pt', map_location='cpu', weights_only=True))
    rows += parent.inputs()
    new = fresh()
    if any(r[1] in bank for r in new):
        raise ValueError('Repeated evaluation question')
    trained = {s for r in rows if r[0] in ('seed', 'added') for s in views.windows(r[1])}
    if any(s in trained for r in new for s in views.windows(r[1])):
        raise ValueError('Repeated training window')
    roles, intents = [r[2] for r in new], [r[3] for r in new]
    oracle = audit(trial.metric(new, roles, intents))
    if oracle['paired']['groups'] != 8 or any(oracle[g]['future_sensitive'] for g in FRESH):
        raise ValueError('Invalid calendar controls')
    roles[0], intents[0] = (1, 1), 1
    if audit(trial.metric(new, roles, intents))[FRESH[0]]['future_sensitive'] != 2:
        raise ValueError('Future-sensitive positive control failed')
    rows += new
    required = dict.fromkeys(trial.prompts(new) + [s for r in rows for s in views.windows(r[1])])
    return rows, bank, [s for s in required if s not in bank]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--encode')
    mode.add_argument('--evaluate')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(6)
    binding = plan()
    rows, bank, texts = prepare_inputs()
    root = args.root
    spec, path, manifest, output = (root/p for p in ('plan.json', 'features.pt', 'manifest.json', 'result.json'))
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(spec, binding)
        print('Plan', sha(spec), 'new', len(texts))
        return
    if read(spec) != binding:
        raise ValueError('Plan drift')
    if args.encode:
        if sha(spec) != args.encode or any(p.exists() for p in (path, manifest, output)):
            raise ValueError('Fresh matching plan required')
        info = parent.extract(texts, bank, path, parent.plan())
        if plan() != binding:
            raise ValueError('Source changed during extraction')
        save(manifest, dict(plan=sha(spec), **info))
        print('Manifest', sha(manifest), info)
        return
    if args.verify and args.verify != sha(output):
        raise ValueError('Changed result')
    expected = args.evaluate or read(output)['manifest']
    if (expected != sha(manifest) or read(manifest)['plan'] != sha(spec)
            or read(manifest)['features'] != sha(path)):
        raise ValueError('Unverified bank')
    extra = torch.load(path, weights_only=True, map_location='cpu')
    if list(extra) != texts:
        raise ValueError('Changed prompt order')
    result = dict(manifest=expected, results=evaluate(rows, bank | extra))
    if args.verify:
        if read(output) != result:
            raise ValueError('Replay drift')
        print('Verified')
    else:
        save(output, result)
    print('Result', sha(output))
    for name, arm in result['results'].items():
        for stage in ('seed', 'updated'):
            state = arm[stage]
            print(name, stage, {k: v['final_correct'] for k, v in state['metrics'].items()},
                  state['calendar']['paired'])


if __name__ == '__main__':
    main()
