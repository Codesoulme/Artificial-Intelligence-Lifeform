"""Isolated reference reading, revision-aware resolution and free decoding."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from scripts import probe_spora_role_completion as completion
from scripts import probe_spora_role_spans as spans
from spora import research_roster_projection as roster
from spora.research_bitemporal_repair import RepairBook
from spora.event_ledger import digest

torch, study, runner = spans.torch, spans.study, completion.runner
save, read, sha = spans.save, spans.read, spans.sha
OLD = spans.ROOT/'runs/research/spora-role-spans-v1-20261215'
PIN = '4fc1212a75c31fcc604acfeae731dd740171dd36ed95782edbd722bb46e3cf6a'
KINDS = ('name0', 'name1', 'empty', 'both', 'pos0', 'pos1')
TERMS = (('甲',), ('乙',), ('无人', '没人'), ('双方', '两人'),
         ('前者', '名单第1位'), ('后者', '名单第2位'))
SCENES = (('dev', '顾晴', '方舟', '配色', '剪辑'), ('held', '曾仪', '何越', '巡场', '报幕'))
DAY, LATE = '2026-04-01', '2026-04-03'


def calibration():
    for i, role in enumerate(('排练', '插花', '验票', '编曲')):
        for label, words in enumerate(TERMS):
            for j, frame in enumerate(('{}负责'+role, role+'由{}负责')):
                word = words[(i+j) % len(words)]
                yield [role+word+'负责' if j and label == 2 else frame.format(word), label]


def cases():
    for split, a, b, task, other in SCENES:
        for rev, form in product(range(2), range(3)):
            names = [a, b][::1-2*rev]
            for mode, values in [('name', (a, b)), ('relative', ('前者', '后者')),
                                 ('digit', ('名单第1位', '名单第2位')),
                                 ('chinese', ('名单第一位', '名单第二位')),
                                 ('empty', ('无人',)), ('both', ('两人',)), ('missing', ('',))]:
                for idx, ref in enumerate(values):
                    if mode == 'name':
                        gold = 'name'+str(names.index(ref))
                    elif len(values) == 2:
                        gold = 'pos'+str(idx)
                    else:
                        gold = mode
                    if form == 2 and len(values) != 2:
                        continue
                    if form == 2:
                        clause = task+'由'+ref+'负责而非'+values[1-idx]
                    elif split == 'dev':
                        clause = (ref+'负责'+task, task+'由'+ref+'负责')[form]
                    else:
                        clause = (ref+'承担'+task, task+'由'+ref+'承担')[form]
                    if mode == 'empty' and form == 1:
                        clause = task+'无人'+('负责' if split == 'dev' else '承担')
                    if mode == 'missing':
                        clause = ('场地已开放', '活动明日开始')[form]
                    record = '，'.join([clause, other+'另行安排'][::1-2*(form % 2)])
                    yield dict(split=split, names=names, task=task, record=record, mode=mode,
                               form=form, rev=rev, idx=idx, gold=gold)


def evidence(record, task, names):
    matches = [(i, j, study.mask(t, names)) for i, j, t in study.spans(record) if task in t]
    if not task or len(matches) > 1:
        raise ValueError('Expected one focus and at most one matching clause')
    return matches[0] if matches else (None, None, None)


def lexical(text):
    found = [kind for kind, words in zip(KINDS, TERMS) if any(w in text for w in words)]
    return found[0] if len(found) == 1 else 'unknown'


def fit_reference(samples, vectors):
    # Same centered ridge objective as the four-class control, with type-specific targets.
    x = torch.stack([vectors[t] for t, _ in samples]).double()
    y = torch.tensor([v for _, v in samples])
    if set(y.tolist()) != set(range(6)) or not torch.isfinite(x).all():
        raise ValueError('Incomplete calibration')
    center = x.mean(0)
    x = study.F.normalize(x-center, dim=1)
    targets = study.F.one_hot(y, 6).double()
    return center, x.T @ torch.linalg.solve(x @ x.T + .1*torch.eye(len(x), dtype=x.dtype), targets)


def classify(text, vectors, head):
    center, weight = head
    scores = (study.F.normalize(vectors[text].double()-center, dim=0) @ weight).tolist()
    label = study.unique(scores)
    if label is None:
        return 'unknown', scores
    # The old head supplies only the index. Infer the type by surface presence.
    if len(scores) == 4 and label < 2 and '甲' not in text and '乙' not in text:
        label += 4
    return KINDS[label], scores


def timeline(names, kind):
    if kind not in KINDS[:2]+KINDS[4:]:
        return [None]*5
    book = RepairBook(lambda *_: 'change')
    field = roster.role_field('duty')

    def report(event, key, value, day):
        book.submit(event, 'stage', key, day, action='report', source='user_statement',
                    effective=DAY, value=value)
        return book.ledger.ledger_head_hash

    def value(version):
        i = int(kind[-1])
        return roster.person_value(names[i]) if kind.startswith('name') else roster.position_value(version, i+1)

    report('v1', roster.ROSTER, roster.roster_value(names), DAY)
    first = report('a', field, value('v1'), DAY)
    changed = report('v2', roster.ROSTER, roster.roster_value(names[::-1]), LATE)
    renewed = report('b', field, value('v2'), LATE)
    book.submit('undo', 'stage', roster.ROSTER, LATE, action='withdraw', target='v2', source='user_undo')
    last = book.ledger.ledger_head_hash
    return [roster.read_role(book, 'stage', 'duty', on=DAY, through_hash=pin, known_by=known).person
            for pin, known in ((first, None), (changed, None), (renewed, None), (last, None), (last, DAY))]


def expected(names, kind):
    if kind.startswith('name'):
        return [names[int(kind[-1])]]*5
    if kind.startswith('pos'):
        a, b = names[::1-2*int(kind[-1])]
        return [a, None, b, None, a]
    return [None]*5


def history():
    if (sha(OLD/'result.json') != PIN or sha(OLD/'manifest.json') != read(OLD/'result.json')['manifest']
            or sha(OLD/'features.json') != read(OLD/'manifest.json')['features']
            or sha(OLD/'features.pt') != read(OLD/'features.json')['features']):
        raise ValueError('Historical artifact drift')
    return torch.load(OLD/'features.pt', weights_only=True, map_location='cpu')


def prompt(row):
    return '名单：'+'和'.join(row['names'])+'。\n'+row['record']+'。\n负责'+row['task']+'的人是'


def plan():
    rows, train = list(cases()), list(calibration())
    texts = [evidence(r['record'], r['task'], r['names'])[2] for r in rows]
    words = list(dict.fromkeys([t for t, _ in train]+[t for t in texts if t]))
    if (len(train) != 48 or len(set(t for t, _ in train)) != 48 or len(rows) != 120
            or len(set(map(prompt, rows))) != len(rows) or {t for t, _ in train}.intersection(texts)):
        raise ValueError('Split overlap or unexpected case count')
    files = [Path(__file__), spans.DATA, *(Path(m.__file__) for m in
             (spans, study, runner, runner.loader, roster, completion, spans.prior.probe.source.dev))]
    files.extend(spans.ROOT/'spora'/n for n in ('research_bitemporal_repair.py', 'event_ledger.py',
                                              'research_clause_actions.py', 'research_clause_intent.py'))
    files.extend(runner.loader.MODEL/n for n in ('config.json', 'tokenizer.json', 'tokenizer_config.json'))
    return dict(synthetic=True, publishable=False, parent=PIN, model=runner.loader.WEIGHT_SHA,
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in files},
                cap=runner.CAP, layer=14, train=train, rows=rows, words=words, limit=completion.LIMIT,
                gate='beat both controls on held references, no wrong persons or lost old answers',
                generate=[i for i, r in enumerate(rows) if r['split']=='held' and r['form']==1])


def run(root, protocol, old, tok):
    model = runner.load_model()
    chat = SimpleNamespace(base=model, tokenizer=tok)
    dev = spans.prior.probe.source.dev
    if dev.LAYER != protocol['layer'] or any(not torch.equal(dev.feature(chat, t), old[t])
                                            for t in list(old)[:48]):
        raise ValueError('Layer or calibration features changed')
    print('48 historical vectors identical', flush=True)
    vectors = {s: dev.feature(chat, s) for s in protocol['words']}
    torch.save(vectors, root/'vectors.pt')
    tokens = []
    for i in protocol['generate']:
        ids = tok.encode(prompt(protocol['rows'][i]), add_special_tokens=False)
        tokens.append(completion.generate(model, tok, ids))
        print('Generated', len(tokens), 'of', len(protocol['generate']), flush=True)
    if sha(runner.loader.MODEL/'model.safetensors') != protocol['model'] or plan() != protocol:
        raise ValueError('Inputs changed')
    save(root/'capture.json', dict(plan=sha(root/'plan.json'), vectors=sha(root/'vectors.pt'),
                                   tokens=tokens, peak=torch.cuda.max_memory_allocated()))


def evaluate(protocol, vectors, old, tokens, tok):
    samples = [(t, i) for i, group in enumerate(read(spans.DATA)['train']) for t in group]
    parent = study.fit(samples, old)
    if [digest(w.numpy().tobytes()) for w in parent] != read(OLD/'result.json')['weights']:
        raise ValueError('Parent weights changed')
    candidate = fit_reference(protocol['train'], vectors)
    controls = []
    for r in spans.fresh(read(spans.DATA)):
        if ':exact' in r.group:
            text = study.mask(list(study.spans(r.record))[r.span][2], r.names)
            controls.append([r.label, *[KINDS.index(classify(text, old, head)[0]) % 4
                                        for head in (parent, candidate)]])
    if len(controls) != 432 or sum(y == p for y, p, _ in controls) != 324:
        raise ValueError('Historical regression drift')
    output, groups = [], defaultdict(list)
    generated = dict(zip(protocol['generate'], tokens, strict=True))
    for i, r in enumerate(protocol['rows']):
        names, gold = r['names'], r['gold']
        start, end, text = evidence(r['record'], r['task'], names)
        item = dict(start=start, end=end, scores={}, pred={}, paths={})
        target = expected(names, gold)
        for method, head in [('parent', parent), ('lexical', None), ('candidate', candidate)]:
            if text is None:
                pred = 'missing'
            elif head is None:
                pred = lexical(text)
            else:
                pred, item['scores'][method] = classify(text, vectors, head)
            path = timeline(names, pred)
            item['pred'][method], item['paths'][method] = pred, path
            groups[r['split'], method].append((pred == gold, path[0] == target[0], path == target,
                                                any(a is not None and a != b for a,b in zip(path, target))))
        if i in generated:
            sentence, status = completion.first_sentence(tok, generated[i])
            answer = sentence.strip().removesuffix('。') if status != 'truncated' else None
            item['free'] = dict(text=sentence, truncated=status == 'truncated',
                                exact_name=target[0] is not None and answer == target[0], named=answer in names)
        output.append(item)
    counts = {s+'_'+m: [sum(col) for col in zip(*rows)] for (s,m), rows in groups.items()}
    passed = (counts['held_candidate'][0] > max(counts['held_parent'][0], counts['held_lexical'][0])
              and not (counts['held_candidate'][3] or counts['dev_candidate'][3])
              and not any(y == p and y != c for y,p,c in controls))
    return dict(output=output, controls=controls, weights=[digest(w.numpy().tobytes()) for w in candidate],
                summary=counts, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root, protocol, old = args.root, plan(), history()
    if set(protocol['words']).intersection(old):
        raise ValueError('Overlap with historical features')
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(root/'plan.json', protocol)
        print(sha(root/'plan.json'), len(protocol['words']), len(protocol['generate']))
        return
    result = root/'result.json'
    if args.verify and sha(result) != args.verify:
        raise ValueError('Wrong result digest')
    pin = args.run or read(result)['plan']
    if sha(root/'plan.json') != pin or read(root/'plan.json') != protocol:
        raise ValueError('Unexpected plan')
    tok = completion.audit.transformers.AutoTokenizer.from_pretrained(runner.loader.MODEL, local_files_only=True)
    if args.run:
        if (root/'vectors.pt').exists() or sha(runner.loader.MODEL/'model.safetensors') != protocol['model']:
            raise ValueError('Capture already exists or model changed')
        run(root, protocol, old, tok)
    capture = read(root/'capture.json')
    if capture['plan'] != pin or capture['vectors'] != sha(root/'vectors.pt') or capture['peak'] > runner.CAP:
        raise ValueError('Unexpected capture')
    vectors = torch.load(root/'vectors.pt', map_location='cpu', weights_only=True)
    report = evaluate(protocol, vectors, old, capture['tokens'], tok)
    report.update(plan=pin, capture=sha(root/'capture.json'))
    if args.verify:
        if report != read(result):
            raise ValueError('Replay drift')
    else:
        save(result, report)
    print(sha(result), report['summary'], report['passed'])


if __name__ == '__main__':
    main()
