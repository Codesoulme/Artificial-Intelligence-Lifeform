"""Opt-in, single-relation revision reads from a complete undated journal."""

import re
import unicodedata

from .research_multi_version_route import parse_lookup_scope
from .research_version_scope import _DATE_HINT, _NONREAD, _ORDINAL_HINT, _RELATIVE_HINT
from .research_version_timeline import VersionQuery
from .revision_routing import parse_revision_reference
from .structural_journal import load_journal
from .structured_recall import identity_matches, relation_label_match, _RELATION_RULES


_UNSUPPORTED = re.compile(r'昨天|明天|去年|前年|上月|上周|将来|未来|暂住|暂居|上一次|前后|之后|以后|后来|那时|倒数|搬家后|迁居后|换工作后')
_PAST = re.compile(r'以前|之前|原来|过去|曾经|原先|先前|较早|早先')
_CHANGE = re.compile(r'(?:变更|修改|更正|更新|调整|改动|搬家|迁居|换工作|转职)(?:之前|以前|前)')
_TIME = re.compile(r'现在|目前|当下|此刻|眼下|当前|最新|最初|最早|过去|原来|曾经|首版|起初|当初')
_NON_QUERY = re.compile(r'翻译|润色|改写|造句|不要|不必|无需|不用|请勿|别查')
_JOIN = re.compile(r'以及|和|与|跟|及|、')
_CALENDAR = re.compile(r'昨天|明天|今天|去年|前年|今年|上月|上周|下周|当日|当年|那天|那年')
_CHOICE = re.compile(r'或者|还是|或是|任选|不确定|记不清')


def revision_position(question, count):
    """Return a zero-based local position, never a global revision or a date."""
    text = unicodedata.normalize('NFKC', question)
    if count < 1 or _NON_QUERY.search(text) or _NONREAD.search(text) or _DATE_HINT.search(text):
        return None
    correction = parse_revision_reference(text, include_span=True)
    if correction is not None:
        if correction['status'] != 'anchored' or correction['number'] >= count:
            return None
        start, end = correction['span']
        rest = text[:start] + text[end:]
        if any(p.search(rest) for p in (_TIME, _RELATIVE_HINT, _ORDINAL_HINT, _UNSUPPORTED, _PAST)):
            return None
        return correction['number'] - (correction['side'] == 'before')
    if _UNSUPPORTED.search(text):
        return None
    query = parse_lookup_scope(text)
    if _CHANGE.search(text) or _PAST.search(text):
        # A generic past reference is unique only when exactly one old value exists.
        if (query is not None or _ORDINAL_HINT.search(text) or count != 2
                or re.search(r'现在|目前|当下|此刻|眼下|当前|最新', text)):
            return None
        return 0
    if query is None:
        if any(p.search(text) for p in (_RELATIVE_HINT, _ORDINAL_HINT, _TIME)):
            return None
        query = VersionQuery('current')
    if query.known_by is not None:
        return None
    if query.kind == 'current':
        return count - 1
    if query.kind == 'previous' and count > 1:
        return count - 2
    if query.kind == 'ordinal' and 1 <= query.coordinate <= count:
        return query.coordinate - 1
    return None


def requested_positions(question, count):
    """Resolve both sides before reading either; no implicit current in a comparison."""
    text = unicodedata.normalize('NFKC', question)
    if _NON_QUERY.search(text):
        return (), 'outside_scope'
    if _DATE_HINT.search(text) or _CALENDAR.search(text):
        return (), 'undated'
    clauses = _JOIN.split(text)
    if len(clauses) > 2 or _CHOICE.search(text):
        return (), 'ambiguous'
    indices = []
    for clause in clauses:
        clause = clause.replace('分别', '') if len(clauses) == 2 else clause
        reference = parse_revision_reference(clause)
        query = parse_lookup_scope(clause)
        if reference and reference['status'] == 'anchored' and reference['number'] >= count:
            return (), 'version_missing'
        if query and ((query.kind == 'ordinal' and query.coordinate > count)
                      or (query.kind == 'previous' and count < 2)):
            return (), 'version_missing'
        if len(clauses) == 2 and not (reference or query or _CHANGE.search(clause) or _PAST.search(clause)):
            return (), 'ambiguous'
        index = revision_position(clause, count)
        if index is None or index in indices:
            return (), 'ambiguous'
        indices.append(index)
    return tuple(indices), None


def revision_evidence(chat, question, *, include_miss=False, allow_pair=False):
    """Resolve only journal-backed addresses, then decode the actual SPORA packet."""
    path = getattr(chat, 'structural_journal_path', None)
    if path is None or not isinstance(question, str) or not question.strip():
        return None
    journal = load_journal(path, chat.structural_checkpoint_sha256)
    if journal['digest'] != chat._working_sha256:
        raise ValueError('Journal changed since loading the structural state')
    timelines = {}
    owners = set()
    for entry in journal['events']:
        event = entry['event']
        if event.get('kind') != 'structured_relation':
            continue
        key = (event['entity'], event['relation'])
        timelines.setdefault(key, []).append(event)
        if identity_matches(question, event['identity_text']):
            owners.add(key[0])
    fields = [field for field in _RELATION_RULES if relation_label_match(question, field)]
    if len(owners) != 1 or _NON_QUERY.search(question):
        return None
    if len(fields) != 1:
        if allow_pair and include_miss and fields:
            return {'kind': 'structured_memory_miss', 'reason': 'ambiguous', 'memory_known': False}
        return None
    key = (next(iter(owners)), fields[0])
    names = {event['identity_text'] for pair, events in timelines.items() if pair[0] == key[0] for event in events}
    if len(names) != 1:
        return None
    identity = names.pop()
    def miss(reason):
        if not include_miss:
            return None
        return {'kind': 'structured_memory_miss', 'identity_text': identity,
                'reason': reason if allow_pair else 'no_unique_record',
                'memory_known': False, 'entity_known': True}

    if key not in timelines:
        return miss('relation_missing')
    events = timelines[key]
    state = chat.state.structured_text
    if state is None or key not in state.relations or events[0]['replace_existing']:
        return None
    # Do not renumber a truncated history after a snapshot or destructive replacement.
    slots = (*state.history.get(key, ()), state.relations[key])
    if [state.records[slot].revision for slot in slots] != [e['revision_after'] for e in events]:
        return None
    if allow_pair:
        indices, reason = requested_positions(question, len(events))
        if not indices:
            return miss(reason)
    else:
        index = revision_position(question, len(events))
        if index is None:
            return miss('ambiguous')
        indices = (index,)
    records = [_read_version(chat, key, events, slots, i) for i in indices]
    if chat._working_sha256 != journal['digest']:
        raise ValueError('Structural state changed during revision lookup')
    if len(records) == 1:
        return records[0]
    return {'kind': 'structured_revision_pair', 'key': key[0], 'relation_label': key[1],
            'identity_text': identity, 'records': records, 'version_count': len(events),
            'answer': '\n'.join(record['fact_text'] for record in records),
            'memory_known': True, 'entity_known': True, 'journal_sha256': journal['digest']}


def _read_version(chat, key, events, slots, index):
    event = events[index]
    record = chat.read_structured_relation(*key, as_of_revision=event['revision_after'])
    if (not record or record['revision'] != event['revision_after'] or record['slot'] != slots[index]
            or record['identity_text'] != event['identity_text'] or record['fact_text'] != event['fact_text']):
        raise ValueError('Decoded revision and supporting event disagree')
    return {'kind': 'structured_memory_answer', 'key': key[0], 'relation_label': key[1],
            'relation_temporal': 'current' if index == len(events) - 1 else 'past',
            'answer': record['fact_text'], 'fact_text': record['fact_text'],
            'identity_text': record['identity_text'], 'slot': record['slot'], 'revision': record['revision'],
            'memory_known': True, 'entity_known': True, 'evidence': 'verified_relation_revision',
            'local_version': index + 1}
