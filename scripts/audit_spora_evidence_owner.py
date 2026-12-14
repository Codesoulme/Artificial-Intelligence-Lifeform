"""Frozen owner swap, order reversal, time-window and unknown-target experiment."""

from datetime import date
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import fit_spora_evidence_owner as dev
from scripts.run_spora_revision_pairs import file_sha256, read, save
from spora.language_training import atomic_save
from spora import research_evidence_owner as owner
from spora.research_context_evidence import Note, LABELS
import torch
from torch.nn import functional as F


SOURCE = ROOT/'runs/research/spora-owner-dev-v1-20261214'
PIN = '497a3a0de1ae0a8b4227ed21e69fae6238b92ff89fd4fef085bed1039f63ad5c'
DATA = ROOT/'data/spora-owner-swap-v1.json'
D1, D2, D3, D4 = (date(2025, 8, i) for i in range(1,5))
ARMS = ('paragraph', 'recent', 'single', 'first', 'last', 'original', 'candidate', 'oracle')


def calibrated(features):
    x = torch.stack([features[t] for group in dev.HEADERS for t in group])
    y = torch.arange(3).repeat_interleave(10)
    folds = torch.arange(len(x)) % 10
    stats, models = {}, {}
    for reg in (1., .1, .01, .001, .0001):
        def fit(keep):
            design = x[keep]
            gram = design @ design.T + reg * torch.eye(len(design))
            return design.T @ torch.linalg.solve(gram, F.one_hot(y[keep], 3).float())
        guesses = torch.empty_like(y)
        for j in range(10):
            guesses[folds == j] = (x[folds == j] @ fit(folds != j)).argmax(1)
        stats[str(reg)] = dict(correct=int((guesses == y).sum()), wrong_owner=int(((guesses != y) & (guesses != 2)).sum()))
        models[reg] = fit(folds >= 0)
    return models[.001], stats


def setup():
    parent = read(SOURCE/'result.json')
    if (file_sha256(SOURCE/'result.json') != PIN or parent['inputs'] != dev.inputs()
            or file_sha256(SOURCE/'heads.pt') != parent['model']):
        raise ValueError('Changed role training inputs')
    head = dev.study.dated.audit.load(SOURCE/'heads.pt')
    if not torch.equal(head['event'], dev.events()) or not torch.equal(head['role'], dev.train(head['features'])):
        raise ValueError('Failed to reconstruct original heads')
    head['candidate'], stats = calibrated(head['features'])
    return head, stats


def scenes(cases):
    for i, (field, people, first, second) in enumerate(cases):
        for swap in (False, True):
            x, y, z = people
            if swap:
                x, y = y, x
            rendered = [(x, first[1], first[0].format(x,y) + '：' + first[2]),
                        (y, second[1], second[0].format(y,x) + '：' + second[2])]
            for rev in (False, True):
                ordered = rendered[::-1] if rev else rendered
                text = ''.join(s for _,_,s in ordered)
                yield i, field, tuple(people), text, tuple(n for n,_,_ in ordered), tuple(k for _,k,_ in ordered)


def validate(data):
    if set(data) != {'alpha', 'beta'}:
        raise ValueError('Missing batch')
    old = [*read(dev.study.DEV)['development'], *(c for g in read(dev.study.TEST).values() for c in g)]
    people = {row[0] for row in old}
    texts = {t for row in old for t in row[-1].values()}
    seen = {t for group in dev.HEADERS for t in group}
    for cases in data.values():
        if len(cases) != 8 or any(sum(c[0] == f for c in cases) != 4 for f in ('residence', 'occupation')):
            raise ValueError('Need eight balanced stories')
        batch = set()
        for _, names, a, b in cases:
            if len(set(names)) != 3 or people.intersection(names) or a[1] == b[1] or 'change' not in (a[1], b[1]):
                raise ValueError('Duplicate subject or missing contrast')
            people.update(names)
            for frame, label, text in (a, b):
                if label not in LABELS or text in texts or any(n in text for n in names):
                    raise ValueError('Repeated or unscoped body')
                texts.add(text)
                parts = owner.split(frame.format(*names[:2]) + '：' + text, names)
                if len(parts) != 1 or parts[0].body != text or parts[0].masked in seen:
                    raise ValueError('Repeated training frame or malformed clause')
                if parts[0].masked:
                    batch.add(parts[0].masked)
        seen.update(batch)


def encode(root, data, binding):
    start = time.perf_counter()
    dev.study.source.suite.verify()
    root.mkdir(exist_ok=False)
    profile, chat = dev.study.source.isolate(root)
    words = {}
    for key, cases in data.items():
        for _,_,people,text,_,_ in scenes(cases):
            for segment in [text, *(t for p in owner.split(text, people) for t in (p.masked,p.body))]:
                if segment and segment not in words:
                    words[segment] = dev.feature(chat, segment)
        print(key, len(words), 'distinct features so far', flush=True)
    dev.study.source.check_isolation(profile,chat)
    if binding != inputs():
        raise ValueError('Changed protocol')
    atomic_save(words, root/'features.pt')
    save(root/'manifest.json',dict(inputs=binding, features=file_sha256(root/'features.pt'),
        seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated(), synthetic=True, publishable=False))


def assess(cases, words, head):
    def grade(text):
        return dev.classify(head['event'], words[text])
    rows = {k:[] for k in ARMS}
    for i,field,people,text,gold,labels in scenes(cases):
        parts = owner.split(text,people)
        scope = ('session',field,'statement','revision')
        old = owner.substitute_names(text, {people[0]:people[1], people[1]:people[0]})
        stream = [Note(scope,D1,D1,old), Note(scope,D1,D2,text,D4)]
        # A replaced version is not read, even after its successor is withdrawn.
        for arm in ARMS:
            def role(masked):
                return int((words[masked] @ head['role' if arm == 'original' else 'candidate']).argmax())
            if arm in ('original', 'candidate'):
                assigned = owner.owners(parts, 'learned', role)
            elif arm == 'oracle':
                assigned = gold
            elif arm in ('paragraph', 'recent'):
                assigned = (None, None)
            else:
                assigned = owner.owners(parts, arm, role)
            answers = []
            for target in people:
                true = owner.choose(gold,target)
                expected = 'uncertain' if true is None else labels[true]
                if arm in ('original','candidate'):
                    def lookup(day):
                        return owner.current_evidence(stream,people,target,as_of=D1,known_by=day,role=role)
                    hit = lookup(D3)
                    prior = owner.current_evidence(stream[:1],people,target,as_of=D1,known_by=D1,role=role)
                    if prior != lookup(D1) or hit != lookup(D2) or lookup(D4) is not None or (hit and hit[0] != 1):
                        raise ValueError('Dated projection drift')
                    selected = None if hit is None else parts.index(hit[1])
                else:
                    selected = 1 if arm == 'recent' else owner.choose(assigned,target)
                if arm == 'paragraph':
                    signal = grade(text)
                else:
                    signal = 'uncertain' if selected is None else grade(parts[selected].body)
                answers.append(dict(target=target, true=true, selected=selected, expected=expected, signal=signal))
            rows[arm].append(dict(case=i, gold=gold, assigned=assigned, answers=answers))
    return {k:summarize(v) for k,v in rows.items()}, rows


def summarize(rows):
    focus = [a for row in rows for a in row['answers'][:2]]
    paired = [all(a['expected']==a['signal'] and a['selected']==a['true'] for a in row['answers'][:2]) for row in rows]
    return dict(owner=sum(n==g for r in rows for n,g in zip(r['assigned'], r['gold'],strict=True)),
        evidence=sum(a['selected']==a['true'] for a in focus),
        wrong_owner=sum(a['selected'] not in (None,a['true']) for a in focus),
        correct=sum(a['signal']==a['expected'] for a in focus),
        grounded=sum(a['signal']==a['expected'] and a['selected']==a['true'] for a in focus),
        pairs=sum(paired), full=sum(all(paired[i:i+4]) for i in range(0,len(rows),4)),
        wrong_person_write=sum(a['selected'] not in (None,a['true']) and a['signal']=='change' for a in focus),
        bystander_write=sum(r['answers'][2]['signal']=='change' for r in rows),
        false_write=sum(a['expected']!='change' and a['signal']=='change' for a in focus),
        missed=sum(a['expected']=='change' and a['signal']!='change' for a in focus),
        deferred=sum(a['signal']=='uncertain' for a in focus))


def inputs():
    return dict(parent=PIN,script=file_sha256(__file__),data=file_sha256(DATA),sources=dev.inputs())


def run(root, stage):
    head, stats = setup()
    data, binding = read(DATA), inputs()
    validate(data)
    if stage == 'encode':
        return encode(root,data,binding)
    manifest = read(root/'manifest.json')
    if stage != 'verify' or manifest['inputs'] != binding or manifest['features'] != file_sha256(root/'features.pt'):
        raise ValueError('Changed features')
    words = dev.study.dated.audit.load(root/'features.pt')
    scores, details = {}, {}
    for group, cases in data.items():
        scores[group],details[group] = assess(cases, words, head)
        print(group, scores[group]['candidate'], 'oracle',scores[group]['oracle'])
    save(root/'details.json',details)
    save(root/'result.json',dict(scores=scores, dev=stats, manifest=file_sha256(root/'manifest.json'),
         details=file_sha256(root/'details.json'), synthetic=True, publishable=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
