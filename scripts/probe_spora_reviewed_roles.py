"""Drive a frozen DeepSeek attribution readout with reviewed synthetic corrections, CPU only."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_feedback_review as simulation
from scripts import audit_spora_owner_generalization as source
from scripts import spora_reviewed_roles as roles
from spora.event_ledger import digest, canonical
from spora.generation_trace import GenerationTrace, witness_value
from spora.value_experience import ValueExperienceStore
from spora.research_feedback_permission import fingerprint
from scripts.run_spora_revision_pairs import read, save, file_sha256
import torch

review = simulation.review
prior = simulation.prior
DATA = ROOT/'runs/research/spora-owner-generalization-v1-20261214'
PIN = 'd297f859343dff0103eb671047f8036f8bfab00286cb32e57b22f510c6a37d61'
SCHEDULE = {'pending': [], 'half': list(range(6)), 'full': list(range(12)),
            'unrelated': list(range(12)), 'changed': list(range(1, 12)), 'renewed': list(range(12)),
            'revoked': list(range(6, 12)), 'empty': []}


def inputs():
    base, words, _ = source.setup()
    result, meta = read(DATA/'result.json'), read(DATA/'features.json')
    # This experiment uses frozen features, not the later time-indexed RepairBook projection.
    original = dict(source.inputs(), projection='7522194ca43a359ac20f9041ce7cc6f887aba6d9e496c916e87cc2a583b3adeb')
    if (file_sha256(DATA/'result.json') != PIN or file_sha256(DATA/'features.json') != result['manifest']
            or meta['inputs'] != original or file_sha256(DATA/'features.pt') != meta['features']):
        raise ValueError('Changed frozen owner evaluation')
    test_words = torch.load(DATA/'features.pt', weights_only=True, map_location='cpu')
    samples = list(source.audit.observations(read(source.study.DATA)['alpha']))
    examples = [(roles.question(text, part.people), part.masked, part.people, part.people.index(gold))
                for _, text, part, gold in samples]
    tests = []
    for batch, cases in read(source.DATA).items():
        for _, _, _, _, parts, targets, _ in source.examples(cases):
            tests.extend((batch, test_words[p.masked], p.people.index(g) if g else 2)
                         for p, g in zip(parts, targets, strict=True))
    anchors = torch.stack([base['features'][s] for group in source.dev.HEADERS for s in group])
    if len(examples) != 12 or len(set(r[1] for r in examples)) != 12 or len(tests) != 56:
        raise ValueError('Unexpected evaluation population')
    return (base['candidate'], anchors, words), examples, tests


def observe(journal, tok, params, examples):
    path = journal.with_suffix(prior.TRACE)
    store = ValueExperienceStore(journal, before_append=lambda e: witness_value(path, journal, e))
    parent = roles.LocalRoles(*params, {})
    # Direct classification, not language generation. The boundary and EOS frame the serialized result only.
    for request, frame, people, _ in examples:
        prompt = tok.encode(request+'\n</think>', add_special_tokens=False)
        ctx = dict(route=roles.ROUTE, facts=[], record_experience=True, question_sha256=digest(request.encode()),
                   synthetic=True, computation='direct_classifier', parent=roles.tensors(parent))
        trace = GenerationTrace(path, tok, prompt, native=False, count=1, streamed=False, context=ctx)
        index = parent.read(params[2][frame])['parent']
        answer = roles.decision((*people, None)[index])
        trace.finish([prompt+tok.encode(answer, add_special_tokens=False)+[tok.eos_token_id]])
        receipt = trace.commit(0)
        store.record_experience(request, answer, provenance_route=roles.ROUTE, provenance_facts=[],
                                generation_event_hash=receipt['event_hash'])


def snapshot(journal, target):
    target.parent.mkdir(exist_ok=False)
    target.write_bytes(journal.read_bytes())
    for suffix in (prior.TRACE, '.explicit.sqlite3', '.review.sqlite3'):
        if journal.with_suffix(suffix).exists():
            review.audit.copy_ledger(journal.with_suffix(suffix), target.with_suffix(suffix))


def collect(root, tok, params, examples):
    journal = root/'isolated.jsonl'
    observe(journal, tok, params, examples)
    key = prior.Ed25519PrivateKey.generate()
    public = key.public_key()
    service = review.Review(journal, tok, public)
    trace, notes, records = review.load(journal, tok)
    turns = list(records)
    refs = []
    for turn, (request, _, people, gold) in zip(turns, examples, strict=True):
        if records[turn]['user_input'] != request:
            raise ValueError('Unexpected source order')
        ref, _ = notes.submit(turn, 'correction', previous=None, text=roles.decision(people[gold]))
        refs.append(ref)
    pins = review.Heads(trace, notes.head, '')
    checks = {}

    def sign(i, action):
        nonlocal pins
        card = service.prepare(pins, refs[i], action)
        envelope = simulation.simulate(service, pins, card, fingerprint(card), key)
        head, duplicate = service.accept(pins, envelope)
        if duplicate:
            raise ValueError('Unexpected duplicate')
        pins = replace(pins, decision=head)

    def capture(name):
        snapshot(journal, root/name/journal.name)
        checks[name] = asdict(pins)

    capture('pending')
    for i in range(12):
        sign(i, 'allow')
        if i == 5:
            capture('half')
    capture('full')
    live = roles.ReviewedRoles(service, *params)
    candidate = live.prepare(pins)
    notes.submit(turns[0], 'preference', previous=None, text='short')
    pins = replace(pins, feedback=notes.head)
    capture('unrelated')
    feature = params[2][examples[0][1]]
    live.read(pins, candidate, [feature])

    def interrupted():
        yield feature
        refs[0], _ = notes.submit(turns[0], 'correction', previous=refs[0], text=notes.notes[refs[0]]['text'])
        yield feature

    try:
        live.read(pins, candidate, interrupted())
    except ValueError as exc:
        if 'Feedback head mismatch' not in str(exc):
            raise
    else:
        raise ValueError('Returned an interrupted batch')
    pins = replace(pins, feedback=notes.head)
    capture('changed')
    sign(0, 'replace')
    capture('renewed')
    for i in range(12):
        sign(i, 'withdraw')
        if i == 5:
            capture('revoked')
    capture('empty')
    return dict(public=public.public_bytes(prior.Encoding.Raw, prior.PublicFormat.Raw).hex(), snapshots=checks)


def evaluate(root, tok, params, examples, tests, manifest):
    public = review.audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(manifest['public']))
    queries = [x for _, x, _ in tests] + list(params[1]) + [params[2][row[1]] for row in examples]
    parent = roles.LocalRoles(*params, {})
    previous, steps = None, {}
    for name, keep in SCHEDULE.items():
        journal = root/name/'isolated.jsonl'
        pins = review.Heads(**manifest['snapshots'][name])
        service = review.Review(journal, tok, public)
        state = service._read(pins)
        active = state.active()
        if previous:
            for suffix in (prior.TRACE, '.explicit.sqlite3', '.review.sqlite3'):
                path = previous.with_suffix(suffix)
                if path.exists():
                    before = review._events(path)
                    if review._events(journal.with_suffix(suffix))[:len(before)] != before:
                        raise ValueError('History forked between snapshots')
        previous = journal
        expected, expected_pins = {}, []
        for i, (row, example) in enumerate(zip(state.records.values(), examples, strict=True)):
            request, frame, people, label = example
            predicted = parent.read(params[2][frame])['parent']
            if (row['user_input'] != request or row['answer'] != roles.decision((*people, None)[predicted])
                    or row['provenance_route'] != roles.ROUTE):
                raise ValueError('Stored parent prediction drift')
            if i in keep:
                ref = state.book.latest[row['generation_event_hash'], 'correction']
                pin, = [p for p, item in active.items() if item['observation'] == ref]
                expected_pins.append(pin)
                expected[frame] = (label, ())
        if set(expected_pins) != set(active):
            raise ValueError('Permission schedule mismatch')
        if name == 'pending':
            live = roles.ReviewedRoles(service, *params)
        else:
            # Advance the reader to the next verified copy without discarding its fitted state.
            live.service = service
            try:
                live.read(pins, handle, queries)
            except ValueError as exc:
                if str(exc) != 'Stale candidate' or name == 'unrelated':
                    raise
            else:
                if name != 'unrelated':
                    raise ValueError('Served an expired fit')
        handle = live.prepare(pins)
        batch = live.read(pins, handle, queries)
        fresh = roles.ReviewedRoles(service, *params)
        if fresh.read(pins, fresh.prepare(pins), queries) != batch:
            raise ValueError('Restart changed the fitted state')
        clean = roles.LocalRoles(*params, dict(sorted(expected.items())))
        preds = batch['predictions']
        if (batch['dependencies'] != sorted(expected_pins) or batch['weights'] != roles.tensors(clean)
                or preds != [clean.read(x) for x in queries]):
            raise ValueError('Mismatch with independently scheduled clean refit')
        if any(p['local'] != p['parent'] for p in preds[len(tests):-len(examples)]):
            raise ValueError('Protected decision changed')
        selected = preds[:len(tests)]
        scores = {}
        for arm in ('parent', 'nearest', 'local'):
            pairs = [(p, label) for p, (_, _, label) in zip(selected, tests, strict=True)]
            scores[arm] = dict(correct=sum(p[arm] == y for p, y in pairs),
                               gained=sum(p[arm] == y != p['parent'] for p, y in pairs),
                               lost=sum(p['parent'] == y != p[arm] for p, y in pairs),
                               wrong_assignment=sum(p[arm] != y and p[arm] != 2 for p, y in pairs),
                               fitted=sum(preds[i-len(examples)][arm] == examples[i][3] for i in keep))
        steps[name] = dict(weights=batch['weights'], handle=handle, dependencies=batch['dependencies'], scores=scores,
                           predictions=[p['local'] for p in selected])
    if (steps['pending'] != steps['empty'] or steps['full'] != steps['unrelated']
            or steps['full']['weights'] != steps['renewed']['weights']
            or steps['full']['handle'] == steps['renewed']['handle']):
        raise ValueError('Rollback or same-value renewal failed')
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verify', metavar='SHA256')
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = args.root/'result.json'
    if args.verify and file_sha256(output) != args.verify:
        raise ValueError('Untrusted result')
    tok = review.audit.tokenizer()
    params, examples, tests = inputs()
    if args.verify:
        saved = read(output)
        manifest = saved['manifest']
    else:
        args.root.mkdir(exist_ok=False)
        manifest = collect(args.root, tok, params, examples)
    steps = evaluate(args.root, tok, params, examples, tests, manifest)
    paths = [Path(__file__), Path(roles.__file__), Path(simulation.__file__), Path(review.__file__),
             ROOT/'scripts/spora_feedback.py', ROOT/'scripts/verify_spora_generation_trace.py']
    paths += [ROOT/'spora'/f'{name}.py' for name in ('generation_trace', 'event_ledger', 'value_experience',
              'research_explicit_feedback', 'research_source_receipt', 'research_feedback_permission')]
    result = dict(manifest=manifest, steps=steps, frozen_evaluation=PIN, synthetic=True, publishable=False,
                  sources={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths})
    if args.verify:
        if canonical(result) != canonical(saved):
            raise ValueError('Changed replay')
    else:
        save(output, result)
    print(file_sha256(output), {k: v['scores']['local'] for k, v in steps.items()})


if __name__ == '__main__':
    main()
