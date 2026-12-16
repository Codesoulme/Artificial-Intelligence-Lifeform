"""Synthetic venue observations. No scheduling, training or use of a personal journal."""
from dataclasses import asdict, replace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from scripts import spora_feedback_review as review
from scripts.probe_spora_feedback_review import simulate
from spora.event_ledger import digest
from spora.generation_trace import GenerationTrace, witness_value
from spora.research_feedback_permission import fingerprint
from spora.value_experience import ValueExperienceStore


ROUTE = 'synthetic_venue_correction_v1'
CASES = (('云帆社', '青瓦厅'), ('晚星社', '银杏厅'), ('微光社', '木棉厅'), ('晴岚社', '拾月厅'))
TARGETS = (0, 2)
JOURNAL = 'fixture.jsonl'


def questions(name):
    return (f'周六{name}的交流会在哪个厅举行？', f'我周六要去参加{name}的交流会，应该去哪个厅？')


def seed(journal, tok):
    path = journal.with_suffix('.generation.sqlite3')
    store = ValueExperienceStore(journal, before_append=lambda e: witness_value(path, journal, e))
    for name, _ in CASES:
        question = questions(name)[0]
        prompt = tok.encode(question, add_special_tokens=False) + tok.encode('</think>', add_special_tokens=False)
        ctx = dict(route=ROUTE, facts=[], record_experience=True, question_sha256=digest(question.encode()),
                   synthetic=True, computation='fixture_placeholder')
        trace = GenerationTrace(path, tok, prompt, native=False, count=1, streamed=False, context=ctx)
        # This placeholder is not a model response or a source of supervision.
        answer = '地点未登记。'
        trace.finish([prompt + tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]])
        ref = trace.commit(0)['event_hash']
        store.record_experience(question, answer, provenance_route=ROUTE, provenance_facts=[],
                                generation_event_hash=ref)


def collect(root, tok):
    journal = root/JOURNAL
    seed(journal, tok)
    key = Ed25519PrivateKey.generate()
    service = review.Review(journal, tok, key.public_key())
    head, notes, records = review.load(journal, tok)
    refs = []
    for turn, (name, venue) in zip(records, CASES, strict=True):
        if records[turn]['user_input'] != questions(name)[0]:
            raise ValueError('Unexpected synthetic source')
        ref, _ = notes.submit(turn, 'correction', previous=None, text=venue)
        refs.append(ref)
    pins = review.Heads(head, notes.head, '')

    def sign(i, action):
        nonlocal pins
        card = service.prepare(pins, refs[i], action)
        signed = simulate(service, pins, card, fingerprint(card), key)
        decision, duplicate = service.accept(pins, signed)
        if duplicate:
            raise ValueError('Unexpected duplicate')
        pins = replace(pins, decision=decision)

    if service.active(pins):
        raise ValueError('Unsigned correction in active set')
    for i in range(len(CASES)):
        sign(i, 'allow')
    allowed = pins
    # Only the decision ledger changes below; keep a historical copy for the paired control.
    before = root/'allowed'/JOURNAL
    before.parent.mkdir(exist_ok=False)
    before.write_bytes(journal.read_bytes())
    for suffix in ('.generation.sqlite3', '.explicit.sqlite3', '.review.sqlite3'):
        review.audit.copy_ledger(journal.with_suffix(suffix), before.with_suffix(suffix))
    for i in TARGETS:
        sign(i, 'withdraw')
    return dict(public=key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                allowed=asdict(allowed), withdrawn=asdict(pins))


def read(service, pins):
    state = service._read(pins)
    names = {questions(name)[0]: name for name, _ in CASES}
    records = {}
    for permission, item in state.active().items():
        ref = item['observation']
        row = state.records[state.book.index[ref].generation]
        if item['scope'] != 'correction' or row['provenance_route'] != ROUTE:
            continue
        name = names[row['user_input']]
        venue = state.book.notes[ref]['text']
        if name in records or len(venue) != 3 or not venue.isalpha() or not venue.endswith('厅'):
            raise ValueError('Ambiguous or invalid venue')
        records[name] = dict(text=f'周六{name}的交流会在{venue}举行。', permission=permission, observation=ref)
    return records


def inputs(records, mode):
    if mode not in ('none', 'all', 'scoped'):
        raise ValueError('Unknown memory mode')
    rows = []
    for name, _ in CASES:
        for question in questions(name):
            selected = [records[k] for k in sorted(records) if mode == 'all' or (mode == 'scoped' and k in question)]
            rows.append(dict(question='\n'.join([r['text'] for r in selected] + [question]),
                             dependencies=[[r['permission'], r['observation']] for r in selected]))
    return rows


def open_snapshot(root, tok, manifest, stage):
    if stage not in ('allowed', 'withdrawn'):
        raise ValueError('Invalid stage')
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(manifest['public']))
    journal = (root/'allowed' if stage == 'allowed' else root)/JOURNAL
    service = review.Review(journal, tok, public)
    return service, review.Heads(**manifest[stage])


def snapshots(root, tok, manifest):
    past, allowed = open_snapshot(root, tok, manifest, 'allowed')
    now, withdrawn = open_snapshot(root, tok, manifest, 'withdrawn')
    old, current = read(past, allowed), read(now, withdrawn)
    decisions, final = review._events(past.path), review._events(now.path)
    if ((allowed.trace, allowed.feedback) != (withdrawn.trace, withdrawn.feedback)
            or len(decisions) != len(CASES) or final[:len(decisions)] != decisions
            or len(final) != len(decisions) + len(TARGETS)):
        raise ValueError('Unrelated review snapshots')
    for i, (name, venue) in enumerate(CASES):
        if (venue not in old[name]['text'] or (name in current) != (i not in TARGETS)
                or (name in current and current[name] != old[name])):
            raise ValueError('Unexpected change to approved sources')
    return old, current
