"""Read-only experiment: resolve a reference, then read its verified UI action."""
from dataclasses import asdict, dataclass
import json
import re

from scripts import spora_reschedule as flow
from scripts.spora_action_membership import Membership, ReadReceipt
from spora.event_ledger import canonical
from spora.research_feedback_permission import fingerprint
from spora.research_ui_action_memory import ActionMemory


ROUTE = 'synthetic_action_address_v1'
GROWTH_ROUTE = 'synthetic_action_address_additions_v1'
CONTINUOUS_ROUTE = 'synthetic_action_address_continuous_v1'
MODES = ('exact', 'lexical', 'reviewed')


def mention(question):
    # Deliberately limited grammar. Never drop a negation or another named item by substring search.
    for pattern in ('「([^「」]+)」现在几点开始？', '现在几点开始的是哪场？我问的是「([^「」]+)」。'):
        match = re.fullmatch(pattern, question)
        if match:
            return match[1]
    return question


def source(scope, phrase, catalog):
    return canonical(dict(scope=scope, phrase=phrase, actions=sorted(catalog)))


def growth_source(scope, phrase, catalog):
    return canonical(dict(scope=scope, phrase=phrase, actions=sorted(catalog),
                          validity='same_scope_with_all_original_actions_and_additions'))


def continuous_source(scope, phrase, catalog, anchor):
    return canonical(dict(scope=scope, phrase=phrase, actions=sorted(catalog),
                          validity='original_actions_continuously_in_scope', since=asdict(anchor)))


def corrections(state, scope, catalog, history=None):
    for pin, permission in state.active().items():
        if permission['scope'] != 'correction':
            continue
        ref = permission['observation']
        row = state.records[state.book.index[ref].generation]
        route = row.get('provenance_route')
        if route not in (ROUTE, GROWTH_ROUTE, CONTINUOUS_ROUTE):
            continue
        request = json.loads(row['user_input'])
        if request['scope'] != scope:
            continue
        original = request['actions']
        phrase = request['phrase']
        action = state.book.notes[ref]['text']
        if (not isinstance(original, list) or not all(isinstance(x, str) for x in original)
                or len(set(original)) != len(original) or action not in original):
            raise ValueError('Unbound action correction')
        if route == CONTINUOUS_ROUTE:
            if history is None:
                raise ValueError('Current membership receipt required')
            anchor = ReadReceipt(**request['since'])
            encoded = continuous_source(scope, phrase, original, anchor)
        else:
            encode = growth_source if route == GROWTH_ROUTE else source
            encoded = encode(scope, phrase, original)
        if encoded != row['user_input']:
            raise ValueError('Unbound action correction')
        if route == CONTINUOUS_ROUTE and not history.continuous(anchor, scope, original):
            continue
        if not set(original).issubset(catalog) or (route == ROUTE and original != sorted(catalog)):
            continue
        yield phrase, action, (pin, ref, 'correction')


@dataclass(frozen=True)
class Match:
    schedule: flow.Schedule
    sources: tuple

    def handle(self, scope, question, mode):
        return fingerprint([ROUTE, scope, question, mode, asdict(self)])


def resolve(catalog, aliases, question, mode):
    if mode not in MODES:
        raise ValueError('Unknown address mode')
    if not catalog:
        return None
    rows = [(s.appointment.name, action, None) for action, s in catalog.items()]
    if mode == 'reviewed':
        rows.extend(aliases)
    observations = {i: [(phrase, action)] for i, (phrase, action, _) in enumerate(rows)}
    memory = ActionMemory(catalog, observations, tuple(observations))
    hit = memory.recall(mention(question), 'lexical' if mode == 'lexical' else 'exact')
    if hit is None:
        return None
    return Match(catalog[hit.label], tuple(sorted(rows[i][2] for i in hit.sources if rows[i][2])))


def lookup(path, registrations, service, pins, queries, *, expected=None, current=None):
    """Host supplies a complete synthetic registration directory, including session membership."""
    registrations, queries = tuple(registrations), tuple(queries)
    boundary = flow.capture(path)
    if current is not None and boundary != current:
        raise ValueError('Stale membership receipt')
    view = flow.snapshot(path, boundary)
    events = view.state.all_ledger_events()
    roots = [e['payload']['ui_instance_id'] for e in events
             if e['kind'] == 'ui.generated']
    if sorted(roots) != sorted(a.root for _, a in registrations) or len(set(roots)) != len(roots):
        raise ValueError('Incomplete or ambiguous registration directory')
    groups = {}
    for scope, appointment in registrations:
        schedule = flow.read(view, appointment)
        groups.setdefault(scope, {})[schedule.action] = schedule
    history = Membership(events) if current is not None else None
    if history is not None and history.groups != {a: s for s, group in groups.items() for a in group}:
        raise ValueError('Incomplete or inconsistent membership history')
    result = []
    with service.snapshot(pins) as state:
        for scope, question, mode in queries:
            catalog = groups.get(scope, {})
            aliases = corrections(state, scope, catalog, history)
            hit = resolve(catalog, aliases, question, mode)
            result.append(hit)
        if flow.capture(path) != boundary:
            raise ValueError('Schedule changed during lookup')
        if expected is not None:
            handles = [hit.handle(*query) if hit else None for hit, query in zip(result, queries, strict=True)]
            if handles != expected:
                raise ValueError('Stale action lookup')
    return result
