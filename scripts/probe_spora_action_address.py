"""Synthetic cross-session address replay. Run via python -m scripts.probe_spora_action_address."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from shutil import copyfile

from scripts import probe_spora_feedback_review as simulation
from scripts import spora_action_address as address
from spora.event_ledger import canonical, digest
from spora.generation_trace import GenerationTrace, witness_value
from spora.value_experience import ValueExperienceStore

flow = address.flow
review = simulation.review
prior = simulation.prior
REGISTRY = (
    ('东', flow.Appointment('蓝晒工坊', 540, 615)),
    ('东', flow.Appointment('草木染工坊', 615, 700)),
    ('西', flow.Appointment('蓝晒工坊', 790, 850)),
    ('西', flow.Appointment('拼布工坊', 880, 800)),
    ('南', flow.Appointment('版画体验', 520, 590)),
    ('南', flow.Appointment('版画体验', 920, 950)),
)
PHRASE = '玩颜色那场'
STAGES = dict(unsigned=None, allowed=0, settled=0, superseded=None, replaced=1,
              conflict=None, restored=1, withdrawn=None)


def cases(alias):
    return [
        ('东', '「蓝晒工坊」现在几点开始？', 0), ('东', '「草木染工坊」现在几点开始？', 1),
        ('西', '「蓝晒工坊」现在几点开始？', 2), ('西', '「拼布工坊」现在几点开始？', 3),
        ('南', '「版画体验」现在几点开始？', None), ('北', '「蓝晒工坊」现在几点开始？', None),
        ('东', '「拼布工坊」现在几点开始？', None), ('东', '「蓝晒讲座」现在几点开始？', None),
        ('东', '「工坊」现在几点开始？', None), ('东', '「玩颜色那场」现在几点开始？', alias),
        ('东', '现在几点开始的是哪场？我问的是「玩颜色那场」。', alias),
        ('西', '「玩颜色那场」现在几点开始？', None), ('东', '蓝晒工坊几点开场呀？', 0),
        ('东', '不是蓝晒工坊，我说的是草木染工坊，什么时候开始？', 1),
        ('东', '草木染工坊和蓝晒工坊哪个？', None), ('东', '前面那场几点？', None),
    ]


def setup(root, tok):
    path, journal = root/'ui.json', root/'isolated.jsonl'
    actions = [flow.request(path, plan) for _, plan in REGISTRY]
    request = address.source('东', PHRASE, actions[:2])
    record_unresolved(journal, tok, request, address.ROUTE, count=2)
    return actions


def record_unresolved(journal, tok, request, route, *, count):
    trace = journal.with_suffix(prior.TRACE)
    store = ValueExperienceStore(journal, before_append=lambda e: witness_value(trace, journal, e))
    prompt = tok.encode(request+'\n</think>', add_special_tokens=False)
    for _ in range(count):
        ctx = dict(route=route, synthetic=True, record_experience=True, facts=[],
                   computation='synthetic_unresolved', question_sha256=digest(request.encode()))
        run = GenerationTrace(trace, tok, prompt, native=False, count=1, streamed=False, context=ctx)
        run.finish([prompt+tok.encode('unresolved', add_special_tokens=False)+[tok.eos_token_id]])
        store.record_experience(request, 'unresolved', provenance_route=route, provenance_facts=[],
                                generation_event_hash=run.commit(0)['event_hash'])


def measure(folder, service, pins, stage, actions):
    cases_now = cases(STAGES[stage])
    queries = [(s, q, m) for m in address.MODES for s, q, _ in cases_now]
    hits = address.lookup(folder/'ui.json', REGISTRY, service, pins, queries)
    states = [(None, 540), (None, 615), (None, 790), (None, 880)]
    if stage not in ('unsigned', 'allowed'):
        states = [(True, 615), (False, 615), (False, 790), (True, 800)]
    rows = []
    for (scope, question, mode), hit, (_, _, gold) in zip(queries, hits, cases_now*len(address.MODES), strict=True):
        actual = actions.index(hit.schedule.action) if hit else None
        state = (hit.schedule.applied, hit.schedule.start.minute) if hit else None
        if hit and (actual >= len(states) or state != states[actual]):
            raise ValueError('Wrong receipt or time for selected action')
        rows.append(dict(scope=scope, question=question, mode=mode, target=gold, selected=actual,
                         state=state, sources=hit.sources if hit else (),
                         handle=hit.handle(scope, question, mode) if hit else None))
    return rows


def collect(root, tok):
    root.mkdir(parents=True, exist_ok=False)
    path, journal = root/'ui.json', root/'isolated.jsonl'
    actions = setup(root, tok)
    owner = prior.Ed25519PrivateKey.generate()
    public = owner.public_key()
    service = review.Review(journal, tok, public)
    head, book, records = review.load(journal, tok)
    first, second = records
    ref, _ = book.submit(first, 'correction', text=actions[0], previous=None)
    pins = review.Heads(head, book.head, '')
    result = dict(actions=actions, public=public.public_bytes(prior.Encoding.Raw, prior.PublicFormat.Raw).hex(),
                  stages={})

    def sign(target, decision):
        nonlocal pins
        card = service.prepare(pins, target, decision)
        signed = simulation.simulate(service, pins, card, address.fingerprint(card), owner)
        pin, duplicate = service.accept(pins, signed)
        if duplicate:
            raise ValueError('Repeated decision')
        pins = replace(pins, decision=pin)

    def record(stage):
        folder = root/stage
        folder.mkdir()
        copyfile(path, folder/path.name)
        copyfile(journal, folder/journal.name)
        for suffix in (prior.TRACE, '.explicit.sqlite3', '.review.sqlite3'):
            if journal.with_suffix(suffix).exists():
                review.audit.copy_ledger(journal.with_suffix(suffix), folder/journal.with_suffix(suffix).name)
        rows = measure(root, service, pins, stage, actions)
        result['stages'][stage] = dict(pins=asdict(pins), boundary=asdict(flow.capture(path)), rows=rows)

    record('unsigned')
    sign(ref, 'allow')
    record('allowed')
    for i, decision, minute in [(3, 'applied', 800), (2, 'rejected', 790),
                                (1, 'rejected', 615), (0, 'applied', 615)]:
        ui = flow.GenerativeUISession.restore(flow.store(path), REGISTRY[i][1].root)
        flow.observe(ui, actions[i], decision, state_code=f'minute-{minute}')
    record('settled')
    ref, _ = book.submit(first, 'correction', text=actions[1], previous=ref)
    pins = replace(pins, feedback=book.head)
    record('superseded')
    sign(ref, 'replace')
    record('replaced')
    other, _ = book.submit(second, 'correction', text=actions[0], previous=None)
    pins = replace(pins, feedback=book.head)
    sign(other, 'allow')
    record('conflict')
    sign(other, 'withdraw')
    record('restored')
    sign(ref, 'withdraw')
    record('withdrawn')
    with (root/'result.json').open('x', encoding='utf-8') as stream:
        stream.write(canonical(result))
    print(digest((root/'result.json').read_bytes()))


def verify(root, tok, expected):
    data = (root/'result.json').read_bytes()
    if digest(data) != expected:
        raise ValueError('Result digest mismatch')
    result = json.loads(data)
    public = review.audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(result['public']))
    for name in STAGES:
        folder = root/name
        entry = result['stages'][name]
        service = review.Review(folder/'isolated.jsonl', tok, public)
        pins = review.Heads(**entry['pins'])
        rows = measure(folder, service, pins, name, result['actions'])
        if asdict(flow.capture(folder/'ui.json')) != entry['boundary'] or canonical(rows) != canonical(entry['rows']):
            raise ValueError('Replay diverged')
        print(name, len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify')
    args = parser.parse_args()
    if args.verify:
        verify(args.output, review.audit.tokenizer(), args.verify)
    else:
        collect(args.output, review.audit.tokenizer())
