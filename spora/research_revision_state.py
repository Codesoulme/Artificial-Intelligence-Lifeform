"""Bounded revision state for explicit role and object-transfer dialogue."""

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from .research_revision_events import entity_key, make_event, source_digest
from .research_revision_ledger import (
    SOURCE_CONFIDENCE,
    make_ledger_event,
    verify_ledger_events,
    verify_ledger_segments,
    write_ledger_segment,
)
from .research_constraint_lifecycle import ConstraintLifecycleState
from .research_topic_scope import infer_topic_scope


NAME = r"[\u3400-\u9fff]{2}"
CLAUSE = re.compile(r"[^，,、；;。！？!?\n]+")
ROLE_ASSIGNMENT = re.compile(
    rf"({NAME})(?:还|同时|另外)?(?:负责|管)([^，,、；;。！？!?\s]{{1,8}})"
)
TRANSFER = re.compile(
    rf"(?<![\u3400-\u9fff])({NAME})(?:又|再|随后|接着)?"
    rf"把(.{{1,18}}?)(?:借给|交给)({NAME})"
)
RETURN = re.compile(
    rf"(.{{1,18}}?)(?:已经)?(?:还给|退回|交回)({NAME})"
)
ITEM_PREFIX = re.compile(r"^(?:一|两|三|四|五|六|七|八|九|十)?(?:本|支|张|把|个|盒|份|瓶)")
UPDATE_PREFIX = re.compile(r"^(?:换成|改为|改由|接替|去做|去做|去|来|由|让|做)")
PRONOUNS = ('她们', '他们', '她', '他')
TRUSTED_WRITE_SOURCES = {'user_statement', 'user_undo', 'user_confirmation'}
SOURCE_LABELS = {
    'tool_receipt': '工具回执',
    'document': '导入文档',
    'web': '网页内容',
    'model_inference': '模型推断',
}
TIME_VALUE = re.compile(
    r"(?:(?:今天|明天|后天|周[一二三四五六日天]|星期[一二三四五六日天])\s*)?"
    r"(?:(?:凌晨|早上|上午|中午|下午|傍晚|晚上|夜里)\s*)?"
    r"(?:\d{1,2}:\d{2}|[零〇一二三四五六七八九十两\d]{1,3}点"
    r"(?:半|\d{1,2}分?|[零〇一二三四五六七八九十]{1,3}分?)?)"
)
TIME_UPDATE = re.compile(
    r"安排在|记为|预计|定为|定在|改到|改成|调整为|更新为|最终确认|最后确认"
)
PURE_TIME_QUERY = re.compile(
    r"几点|什么时间|哪一刻|哪个时刻|只回答时间|只给时间|"
    r"时间是什么|最终时间|确认.*时间"
)
TIME_OR_PLACE_QUERY = re.compile(r"地点|在哪里|哪儿|场所|地址")
LOCATION_PUT = re.compile(
    r"(?P<actor>[\u3400-\u9fff]{1,12})(?:把|将)"
    r"(?P<item>[^，,。；;！？!?]{1,20}?)"
    r"(?:放在|放到|留在|摆到)(?P<place>[^，,。；;！？!?]{1,20})"
)
LOCATION_MOVE = re.compile(
    r"(?P<actor>[\u3400-\u9fff]{1,12})(?:随后|后来|又|再|接着)?"
    r"(?:把|将)(?P<item>[^，,。；;！？!?]{1,20}?)"
    r"(?:拿到|带到|移到|搬进|放进|放入)(?P<place>[^，,。；;！？!?]{1,20})"
)
LOCATION_QUERY = re.compile(
    r"(?:现在|目前)?(?P<item>[^，,。；;！？!?\s]{1,20})"
    r"(?:在哪里|在哪儿|在哪)"
)
LOCATION_FALLBACK_QUERY = re.compile(r"如果.*?没有.*?(?:回|去)哪里找")
PURCHASE_UPDATE = re.compile(
    r"(?:要买|想买|决定买|改买|买)\s*"
    r"(?P<quantity>[一二三四五六七八九十两\d]+(?:斤|公斤|个|本|盒|件|份)?)\s*"
    r"(?P<item>[\u3400-\u9fff]{1,12})"
)
PURCHASE_QUERY = re.compile(r"(?:最终|最后).{0,8}(?:买|购)")
UNKNOWN_DIRECT = re.compile(
    r"猜猜|没有告诉你|没有给我看|没给我看|看不到|未公开数|隐藏位置|"
    r"门外是否|不许猜|我现在在哪座城市"
)
UNKNOWN_MEMORY = re.compile(
    r"([\u4e00-\u9fff]{2})(?:的)?"
    r"(电话|生日|年龄|住址|住在哪里|今天吃了什么)"
)
FACT_SOURCE_PRIORITY = {
    'model_inference': 0,
    'web': 1,
    'document': 2,
    'tool_receipt': 3,
    'user_statement': 4,
    'user_confirmation': 5,
}


def item_name(value):
    value = value.strip().replace(" ", "")
    value = ITEM_PREFIX.sub("", value)
    return value


@dataclass
class RevisionState:
    """Store current symbolic values inside one bounded conversation."""

    roles: dict[str, str] = field(default_factory=dict)
    holders: dict[str, str] = field(default_factory=dict)
    lenders: dict[str, str] = field(default_factory=dict)
    names: set[str] = field(default_factory=set)
    role_focus: str | None = None
    holder_focus: str | None = None
    history: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)
    timestamps: dict[str, str] = field(default_factory=dict)
    conflicts: dict[str, dict] = field(default_factory=dict)
    pending: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    time_value: str | None = None
    time_history: list[str] = field(default_factory=list)
    locations: dict[str, str] = field(default_factory=dict)
    location_history: dict[str, list[str]] = field(default_factory=dict)
    location_focus: str | None = None
    constraint_active: dict[str, object] = field(default_factory=dict)
    constraint_revoked: dict[str, list[object]] = field(default_factory=dict)
    constraint_lifecycle: ConstraintLifecycleState = field(default_factory=ConstraintLifecycleState)
    facts: dict[str, object] = field(default_factory=dict)
    fact_records: dict[str, list[dict]] = field(default_factory=dict)
    fact_conflicts: dict[str, dict] = field(default_factory=dict)
    ledger_events: list[dict] = field(default_factory=list)
    ledger_head_hash: str = ''
    ledger_event_count: int = 0
    ledger_base_event_id: str | None = None
    ledger_base_hash: str = ''
    ledger_segments: list[dict] = field(default_factory=list)
    ledger_root: str | None = None
    session_id: str = 'local'

    @property
    def focus(self):
        return self.role_focus if self.role_focus is not None else self.holder_focus

    @focus.setter
    def focus(self, value):
        self.role_focus = value

    def reset(self):
        self.roles.clear()
        self.holders.clear()
        self.lenders.clear()
        self.names.clear()
        self.role_focus = None
        self.holder_focus = None
        self.history.clear()
        self.events.clear()
        self.sources.clear()
        self.timestamps.clear()
        self.conflicts.clear()
        self.pending.clear()
        self.decisions.clear()
        self.time_value = None
        self.time_history.clear()
        self.locations.clear()
        self.location_history.clear()
        self.location_focus = None
        self.constraint_active.clear()
        self.constraint_revoked.clear()
        self.constraint_lifecycle = ConstraintLifecycleState()
        self.facts.clear()
        self.fact_records.clear()
        self.fact_conflicts.clear()
        self.ledger_events.clear()
        self.ledger_head_hash = ''
        self.ledger_event_count = 0
        self.ledger_base_event_id = None
        self.ledger_base_hash = ''
        self.ledger_segments.clear()

    def snapshot(self):
        return {
            'roles': dict(self.roles),
            'holders': dict(self.holders),
            'lenders': dict(self.lenders),
            'names': sorted(self.names),
            'role_focus': self.role_focus,
            'holder_focus': self.holder_focus,
            'conflicts': {key: dict(value) for key, value in self.conflicts.items()},
            'pending': [dict(value) for value in self.pending],
            'decisions': [dict(value) for value in self.decisions],
            'time_value': self.time_value,
            'time_history': list(self.time_history),
            'locations': dict(self.locations),
            'location_history': {
                item: list(values) for item, values in self.location_history.items()
            },
            'location_focus': self.location_focus,
            'constraint_active': dict(self.constraint_active),
            'constraint_revoked': {
                family: list(values) for family, values in self.constraint_revoked.items()
            },
            'constraint_lifecycle': self.constraint_lifecycle.snapshot(),
            'facts': dict(self.facts),
            'fact_records': {
                fact: [dict(record) for record in records]
                for fact, records in self.fact_records.items()
            },
            'fact_conflicts': {
                fact: dict(conflict) for fact, conflict in self.fact_conflicts.items()
            },
            'ledger_events': [
                copy.deepcopy(event) for event in self.ledger_events
            ],
            'ledger_head_hash': self.ledger_head_hash,
            'ledger_event_count': self.ledger_event_count,
            'ledger_base_event_id': self.ledger_base_event_id,
            'ledger_base_hash': self.ledger_base_hash,
            'ledger_segments': copy.deepcopy(self.ledger_segments),
        }

    def restore(self, snapshot):
        self.roles = dict(snapshot['roles'])
        self.holders = dict(snapshot['holders'])
        self.lenders = dict(snapshot['lenders'])
        self.names = set(snapshot['names'])
        self.role_focus = snapshot.get('role_focus')
        self.holder_focus = snapshot.get('holder_focus')
        self.conflicts = {
            key: dict(value) for key, value in snapshot.get('conflicts', {}).items()
        }
        self.pending = [dict(value) for value in snapshot.get('pending', ())]
        self.decisions = [dict(value) for value in snapshot.get('decisions', ())]
        self.time_value = snapshot.get('time_value')
        self.time_history = list(snapshot.get('time_history', ()))
        self.locations = dict(snapshot.get('locations', {}))
        self.location_history = {
            item: list(values)
            for item, values in snapshot.get('location_history', {}).items()
        }
        self.location_focus = snapshot.get('location_focus')
        self.constraint_active = dict(snapshot.get('constraint_active', {}))
        self.constraint_revoked = {
            family: list(values)
            for family, values in snapshot.get('constraint_revoked', {}).items()
        }
        self.constraint_lifecycle = ConstraintLifecycleState()
        if snapshot.get('constraint_lifecycle'):
            self.constraint_lifecycle.restore(snapshot['constraint_lifecycle'])
        self.facts = dict(snapshot.get('facts', {}))
        self.fact_records = {
            fact: [dict(record) for record in records]
            for fact, records in snapshot.get('fact_records', {}).items()
        }
        self.fact_conflicts = {
            fact: dict(conflict)
            for fact, conflict in snapshot.get('fact_conflicts', {}).items()
        }
        self.ledger_events = copy.deepcopy(snapshot.get('ledger_events', ()))
        self.ledger_head_hash = snapshot.get('ledger_head_hash', '')
        self.ledger_event_count = snapshot.get(
            'ledger_event_count',
            len(self.ledger_events),
        )
        self.ledger_base_event_id = snapshot.get('ledger_base_event_id')
        self.ledger_base_hash = snapshot.get('ledger_base_hash', '')
        self.ledger_segments = copy.deepcopy(snapshot.get('ledger_segments', ()))

    def update_fact(self, fact, value, *, source_kind='user_statement', text='', turn=None,
                    source_ref=None):
        turn = len(self.events) + 1 if turn is None else int(turn)
        source_ref = str(source_ref) if source_ref is not None else None
        priority = FACT_SOURCE_PRIORITY.get(source_kind, 0)
        record = {
            'fact': fact,
            'value': value,
            'source_kind': source_kind,
            'source_ref': source_ref,
            'turn': turn,
            'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
            'text': text,
            'priority': priority,
        }
        self.fact_records.setdefault(fact, []).append(record)
        del self.fact_records[fact][:-32]
        ledger_event = self.append_ledger_event(
            'fact.recorded',
            record,
            source=source_kind,
            idempotency_key=(
                f'fact:{self.ledger_event_count}:{fact}:{source_kind}:'
                f'{source_digest(text)}:{source_digest(str(source_ref))}'
            ),
        )
        record['ledger_event_id'] = ledger_event['event_id']
        record['ledger_event_hash'] = ledger_event['event_hash']
        prior = self.fact_records[fact][:-1]
        current = (
            max(prior, key=lambda item: (item['priority'], item['turn']))
            if prior else None
        )
        if current is None or priority > current['priority']:
            self.facts[fact] = value
            self.fact_conflicts.pop(fact, None)
        elif priority == current['priority'] and value != current['value']:
            self.fact_conflicts[fact] = {
                'fact': fact,
                'candidates': [current['value'], value],
                'sources': [current['source_kind'], source_kind],
                'records': [current, record],
                'question': f'{fact}存在来源冲突：以之前的值还是最新值为准？',
            }
        return True

    def resolve_fact_conflict(self, fact, choice):
        conflict = self.fact_conflicts.get(fact)
        if conflict is None:
            return False
        if choice in ('old', 'previous'):
            value = conflict['candidates'][0]
        elif choice in ('new', 'latest'):
            value = conflict['candidates'][1]
        else:
            raise ValueError('Fact conflict choice must be old or new')
        self.facts[fact] = value
        self.fact_conflicts.pop(fact, None)
        self.append_ledger_event(
            'fact.conflict_resolved',
            {
                'fact': fact,
                'choice': choice,
                'value': value,
            },
            source='user_statement',
            idempotency_key=f'fact-conflict:{self.ledger_event_count}:{fact}:{choice}',
        )
        return True

    def resolve_fact_conflicts(self, text):
        if not self.fact_conflicts:
            return False
        if re.search(r'之前|原来|旧值|前一个为准', text):
            choice = 'old'
        elif re.search(r'最新|后来|现在|新值|后一个为准', text):
            choice = 'new'
        else:
            return False
        changed = False
        for fact in list(self.fact_conflicts):
            changed |= self.resolve_fact_conflict(fact, choice)
        return changed

    def constraint_state(self):
        from .research_constraint_state import ConstraintState
        if self.constraint_lifecycle.records:
            return self.constraint_lifecycle.compile_constraints(facts=self.facts)
        return ConstraintState(
            active=dict(self.constraint_active),
            revoked={
                family: list(values)
                for family, values in self.constraint_revoked.items()
            },
        )

    def _refresh_constraint_projection(self):
        compiled = self.constraint_state()
        self.constraint_active = dict(compiled.active)
        self.constraint_revoked = {
            family: list(values) for family, values in compiled.revoked.items()
        }
        return compiled

    def consume_constraint_exceptions(self, *, turn=None):
        scope = self.constraint_lifecycle.current_scope or 'conversation'
        turn = (
            len(self.events) + len(self.constraint_lifecycle.records) + 1
            if turn is None else turn
        )
        changed = self.constraint_lifecycle.consume_exceptions(scope, turn=turn) > 0
        if changed:
            self._refresh_constraint_projection()
            self.append_ledger_event(
                'constraint.exceptions_consumed',
                {'scope': scope, 'turn': turn},
                source='user_statement',
                idempotency_key=(
                    f'constraint-exceptions:{self.ledger_event_count}:{scope}:{turn}'
                ),
            )
        return changed

    def _apply_constraint_edits(self, text):
        from .research_constraint_parser import apply_constraint_edits
        from .research_constraint_lifecycle_parser import (
            constraint_condition,
            fact_updates,
            is_local_exception,
            lifecycle_action,
        )
        scope = infer_topic_scope(
            text,
            self.constraint_lifecycle.current_scope,
        )
        self.constraint_lifecycle.switch_scope(scope)
        changed = False
        resolved = self.resolve_fact_conflicts(text)
        changed = changed or resolved
        updates = fact_updates(text)
        if updates:
            turn = len(self.events) + 1
            for fact, value in updates.items():
                self.update_fact(
                    fact,
                    value,
                    source_kind='user_statement',
                    text=text,
                    turn=turn,
                )
            changed = True
        action = lifecycle_action(text)
        turn = len(self.events) + len(self.constraint_lifecycle.records) + 1
        if action == 'suspend':
            lifecycle_changed = self.constraint_lifecycle.suspend_scope(scope, turn=turn) > 0
            self._refresh_constraint_projection()
            if lifecycle_changed:
                self.append_ledger_event(
                    'constraint.lifecycle_changed',
                    {'action': 'suspend', 'scope': scope, 'turn': turn},
                    source='user_statement',
                    idempotency_key=(
                        f'constraint-lifecycle:{self.ledger_event_count}:'
                        f'suspend:{scope}:{turn}'
                    ),
                )
            return lifecycle_changed or changed
        if action == 'resume':
            lifecycle_changed = self.constraint_lifecycle.resume_scope(scope, turn=turn) > 0
            self._refresh_constraint_projection()
            if lifecycle_changed:
                self.append_ledger_event(
                    'constraint.lifecycle_changed',
                    {'action': 'resume', 'scope': scope, 'turn': turn},
                    source='user_statement',
                    idempotency_key=(
                        f'constraint-lifecycle:{self.ledger_event_count}:'
                        f'resume:{scope}:{turn}'
                    ),
                )
            return lifecycle_changed or changed
        if action == 'consume_exception':
            lifecycle_changed = (
                self.constraint_lifecycle.consume_exceptions(scope, turn=turn) > 0
            )
            self._refresh_constraint_projection()
            if lifecycle_changed:
                self.append_ledger_event(
                    'constraint.lifecycle_changed',
                    {'action': 'consume_exception', 'scope': scope, 'turn': turn},
                    source='user_statement',
                    idempotency_key=(
                        f'constraint-lifecycle:{self.ledger_event_count}:'
                        f'consume:{scope}:{turn}'
                    ),
                )
            return lifecycle_changed or changed

        state = self.constraint_state()
        before_active = dict(state.active)
        if not apply_constraint_edits(text, state):
            if changed:
                self._refresh_constraint_projection()
            return changed
        exception = is_local_exception(text)
        condition = constraint_condition(text)
        for family in sorted(set(before_active) | set(state.active)):
            old = before_active.get(family)
            new = state.active.get(family)
            if old == new:
                continue
            if exception:
                if new is not None:
                    self.constraint_lifecycle.add_exception(
                        scope,
                        family,
                        new,
                        turn=turn,
                    )
                event_action = 'exception'
            elif old is None:
                self.constraint_lifecycle.add(
                    scope,
                    family,
                    new,
                    turn=turn,
                    condition=condition,
                )
                event_action = 'add'
            elif new is None:
                self.constraint_lifecycle.revoke(scope, family, turn=turn)
                event_action = 'revoke'
            else:
                self.constraint_lifecycle.amend(
                    scope,
                    family,
                    new,
                    turn=turn,
                    condition=condition,
                )
                event_action = 'amend'
            self.append_ledger_event(
                'constraint.changed',
                {
                    'action': event_action,
                    'scope': scope,
                    'family': family,
                    'old_value': old,
                    'new_value': new,
                    'condition': condition,
                    'turn': turn,
                },
                source='user_statement',
                idempotency_key=(
                    f'constraint:{self.ledger_event_count}:{scope}:{family}:{turn}'
                ),
            )
        self._refresh_constraint_projection()
        return True

    def ledger_snapshot(self):
        return {
            'events': [dict(event) for event in self.events],
            'sources': dict(self.sources),
            'timestamps': dict(self.timestamps),
            'ledger_events': copy.deepcopy(self.ledger_events),
            'ledger_head_hash': self.ledger_head_hash,
            'ledger_event_count': self.ledger_event_count,
            'ledger_base_event_id': self.ledger_base_event_id,
            'ledger_base_hash': self.ledger_base_hash,
            'ledger_segments': copy.deepcopy(self.ledger_segments),
        }

    def restore_ledger(self, snapshot):
        self.events = [dict(event) for event in snapshot['events']]
        self.sources = dict(snapshot['sources'])
        self.timestamps = dict(snapshot['timestamps'])
        self.ledger_events = copy.deepcopy(snapshot.get('ledger_events', ()))
        self.ledger_head_hash = snapshot.get('ledger_head_hash', '')
        self.ledger_event_count = snapshot.get(
            'ledger_event_count',
            len(self.ledger_events),
        )
        self.ledger_base_event_id = snapshot.get('ledger_base_event_id')
        self.ledger_base_hash = snapshot.get('ledger_base_hash', '')
        self.ledger_segments = copy.deepcopy(snapshot.get('ledger_segments', ()))

    def append_ledger_event(self, kind, payload, *, source, idempotency_key,
                            confidence=None, event_id=None, monotonic_ns=None,
                            wall_ns=None):
        for event in self.ledger_events:
            if event['idempotency_key'] == idempotency_key:
                return {**copy.deepcopy(event), 'duplicate': True}
        parent = self.ledger_events[-1] if self.ledger_events else None
        event = make_ledger_event(
            kind,
            copy.deepcopy(payload),
            source=source,
            idempotency_key=idempotency_key,
            parent_event_id=(
                parent['event_id'] if parent else self.ledger_base_event_id
            ),
            parent_hash=parent['event_hash'] if parent else self.ledger_base_hash,
            state_version=self.ledger_event_count,
            confidence=confidence,
            event_id=event_id,
            monotonic_ns=monotonic_ns,
            wall_ns=wall_ns,
        )
        self.ledger_events.append(event)
        self.ledger_head_hash = event['event_hash']
        self.ledger_event_count += 1
        return {**event, 'duplicate': False}

    def verify_event_ledger(self):
        return self._load_and_verify_ledger()['summary']

    def _load_and_verify_ledger(self):
        if self.ledger_segments and self.ledger_root is None:
            raise ValueError('Revision ledger segment root is unavailable')
        segment_events = []
        segment_head_event_id = None
        segment_head_hash = ''
        segment_next_version = 0
        if self.ledger_segments:
            segments = verify_ledger_segments(
                self.ledger_segments,
                self.ledger_root,
            )
            segment_events = segments['events']
            segment_head_event_id = segments['head_event_id']
            segment_head_hash = segments['head_hash']
            segment_next_version = segments['next_version']
        start_version = self.ledger_event_count - len(self.ledger_events)
        if start_version < 0:
            raise ValueError('Revision ledger event count is invalid')
        if self.ledger_segments:
            if (
                segment_next_version != start_version
                or segment_head_event_id != self.ledger_base_event_id
                or segment_head_hash != self.ledger_base_hash
            ):
                raise ValueError('Revision ledger active base does not match segments')
            initial_parent_event_id = segment_head_event_id
            initial_parent_hash = segment_head_hash
            initial_version = segment_next_version
        else:
            initial_parent_event_id = self.ledger_base_event_id
            initial_parent_hash = self.ledger_base_hash
            initial_version = start_version
        active = verify_ledger_events(
            self.ledger_events,
            initial_parent_event_id=initial_parent_event_id,
            initial_parent_hash=initial_parent_hash,
            start_version=initial_version,
        )
        if (
            active['next_version'] != self.ledger_event_count
            or active['head_hash'] != self.ledger_head_hash
        ):
            raise ValueError('Revision ledger head mismatch')
        return {
            'events': segment_events + list(self.ledger_events),
            'summary': {
                'events': self.ledger_event_count,
                'active_events': len(self.ledger_events),
                'segments': len(self.ledger_segments),
                'head_hash': active['head_hash'],
                'head_event_id': active['head_event_id'],
            },
        }

    def all_ledger_events(self):
        return list(self._load_and_verify_ledger()['events'])

    def compact_ledger(self, root, *, max_active_events=2048, keep_events=512):
        if type(max_active_events) is not int or max_active_events < 1:
            raise ValueError('Invalid active ledger event limit')
        if type(keep_events) is not int or not 1 <= keep_events < max_active_events:
            raise ValueError('Invalid ledger retention window')
        if len(self.ledger_events) <= max_active_events:
            return None
        archive_count = len(self.ledger_events) - keep_events
        archived = self.ledger_events[:archive_count]
        active = self.ledger_events[archive_count:]
        start_version = self.ledger_event_count - len(self.ledger_events)
        manifest = write_ledger_segment(
            root,
            archived,
            initial_parent_event_id=self.ledger_base_event_id,
            initial_parent_hash=self.ledger_base_hash,
            start_version=start_version,
        )
        self.ledger_segments.append(manifest)
        self.ledger_base_event_id = archived[-1]['event_id']
        self.ledger_base_hash = archived[-1]['event_hash']
        self.ledger_events = active
        self.ledger_root = str(Path(root).resolve())
        self.verify_event_ledger()
        return {
            'archived_events': len(archived),
            'active_events': len(active),
            'segment': manifest,
        }

    def rebuild_legacy_ledger(self):
        if self.ledger_event_count or self.ledger_events or self.ledger_segments:
            return 0
        rows = []

        def add_row(kind, payload, source, target, timestamp):
            source = (
                source if source in SOURCE_CONFIDENCE
                else 'model_inference'
            )
            rows.append({
                'kind': kind,
                'payload': copy.deepcopy(payload),
                'source': source,
                'target': target,
                'timestamp': timestamp or '1970-01-01T00:00:00+00:00',
                'order': len(rows),
            })

        for event in self.events:
            add_row(
                'memory.changed',
                event,
                event.get('source_kind'),
                event,
                event.get('recorded_at_utc'),
            )
        for records in self.fact_records.values():
            for record in records:
                add_row(
                    'fact.recorded',
                    record,
                    record.get('source_kind'),
                    record,
                    record.get('recorded_at_utc'),
                )
        for candidate in self.pending:
            add_row(
                'candidate.queued',
                candidate,
                candidate.get('source_kind'),
                candidate,
                candidate.get('recorded_at_utc'),
            )
        for decision in self.decisions:
            status = decision.get('status')
            add_row(
                f'candidate.{status or "decided"}',
                decision,
                'user_confirmation' if status == 'accepted' else 'user_statement',
                decision,
                decision.get('recorded_at_utc'),
            )
        rows.sort(key=lambda row: (row['timestamp'], row['order']))
        for index, row in enumerate(rows):
            payload = {**row['payload'], 'legacy_migrated': True}
            try:
                wall_ns = int(
                    datetime.fromisoformat(
                        row['timestamp'].replace('Z', '+00:00')
                    ).timestamp() * 1_000_000_000
                )
            except (TypeError, ValueError, OverflowError):
                wall_ns = 0
            legacy_key = f"{index}:{row['kind']}"
            event = self.append_ledger_event(
                row['kind'],
                payload,
                source=row['source'],
                idempotency_key=f'legacy:{index}:{row["kind"]}',
                event_id=f'legacy-{source_digest(legacy_key)[:32]}',
                monotonic_ns=index,
                wall_ns=wall_ns,
            )
            row['target']['ledger_event_id'] = event['event_id']
            row['target']['ledger_event_hash'] = event['event_hash']
        return len(rows)

    def rebuild_provenance(self):
        self.sources.clear()
        self.timestamps.clear()
        for event in self.events:
            self.sources[event['key']] = event['source_label']
            self.timestamps[event['key']] = event['time_label']

    def _record_changes(self, before, text, *, source_kind='user_statement'):
        changes = []
        for entity_kind, old_values, new_values in (
            ('role', before['roles'], self.roles),
            ('item', before['holders'], self.holders),
            ('location', before['locations'], self.locations),
        ):
            for entity in sorted(set(old_values) | set(new_values)):
                old_value = old_values.get(entity)
                new_value = new_values.get(entity)
                if old_value != new_value:
                    changes.append((entity_kind, entity, old_value, new_value))
        changed = False
        update_number = max(
            (event.get('update', event['sequence']) for event in self.events),
            default=0,
        ) + 1
        for entity_kind, entity, old_value, new_value in changes:
            key = entity_key(entity_kind, entity)
            prior = next(
                (event for event in reversed(self.events) if event['key'] == key),
                None,
            )
            explicit_correction = bool(re.search(
                r"换成|改为|改由|不是|纠正|更正|更新|接替|取消|"
                r"不再负责|不再管|移除|删除|为准",
                text,
            ))
            valid_handoff = (
                entity_kind == 'item'
                and prior is not None
                and prior['new_value'] == old_value
                and (
                    old_value in text
                    or bool(re.search(r"还给|退回|交回", text))
                )
            )
            if (prior is not None and old_value is not None and new_value is not None
                    and old_value != new_value and source_kind == 'user_statement'
                    and not explicit_correction and not valid_handoff
                    and entity_kind != 'location'):
                candidates = [old_value, new_value]
                subject = (
                    '负责'
                    if entity_kind == 'role'
                    else '拿着'
                )
                self.conflicts[key] = {
                    'key': key,
                    'entity_kind': entity_kind,
                    'entity': entity,
                    'candidates': candidates,
                    'event_sequences': [prior['sequence'], len(self.events) + 1],
                    'question': f'{entity}由{candidates[0]}还是{candidates[1]}{subject}？',
                }
            elif explicit_correction or valid_handoff:
                self.conflicts.pop(key, None)
            event = make_event(
                len(self.events) + 1, update_number, entity_kind, entity, old_value, new_value,
                source_kind=source_kind, text=text,
                undo_of=prior['sequence'] if source_kind == 'user_undo' and prior else None,
                session_id=self.session_id,
            ).as_dict()
            ledger_event = self.append_ledger_event(
                'memory.changed',
                event,
                source=source_kind,
                idempotency_key=(
                    f'memory:{self.ledger_event_count}:{source_kind}:'
                    f'{event["sequence"]}:{event["key"]}:{source_digest(text)}'
                ),
            )
            event['ledger_event_id'] = ledger_event['event_id']
            event['ledger_event_hash'] = ledger_event['event_hash']
            self.events.append(event)
            changed = True
        if changed:
            self.rebuild_provenance()
        return changed

    def _apply_explicit_roles(self, text):
        before = dict(self.roles)
        for match in ROLE_ASSIGNMENT.finditer(text):
            name, task = match.groups()
            self.names.add(name)
            self.roles[task] = name
            self.role_focus = name
        cancel = re.search(r"取消([^，,；;。！？!?]+)", text)
        if cancel is not None:
            canceled = cancel.group(1).strip()
            for task in tuple(self.roles):
                if task and task in canceled:
                    self.roles.pop(task, None)
        update = re.search(r"(?:改成|改为|改由)([^。！？!?]+)", text)
        if update is not None:
            for raw in re.split(r"[、，,；;]", update.group(1)):
                segment = raw.strip()
                if not segment or segment.startswith('取消'):
                    continue
                name = next(
                    (
                        candidate for candidate in
                        sorted(self.names, key=len, reverse=True)
                        if segment.startswith(candidate)
                    ),
                    None,
                )
                if name is None:
                    continue
                task = segment[len(name):].strip()
                stripped = re.sub(r"^(?:负责|去|来|做|发|管|做)", '', task)
                if task not in self.roles and stripped in self.roles:
                    task = stripped
                elif task not in self.roles:
                    task = stripped
                if task and len(task) <= 12:
                    self.roles[task] = name
                    self.role_focus = name
        return self.roles != before

    def _apply_explicit_transfers(self, text):
        before = (dict(self.holders), dict(self.lenders))
        for lender, value, holder in TRANSFER.findall(text):
            item = item_name(value)
            if not item:
                continue
            self.names.update((lender, holder))
            if item not in self.lenders:
                self.lenders[item] = lender
            self.holders[item] = holder
            self.holder_focus = holder
        for value, holder in RETURN.findall(text):
            item = item_name(value)
            if item and holder in self.names:
                self.holders[item] = holder
                self.holder_focus = holder
        return (self.holders, self.lenders) != before

    def _canonical_location_item(self, item):
        item = item.strip()
        if item in self.locations:
            return item
        matches = [
            known for known in self.locations
            if known.endswith(item) or item.endswith(known)
        ]
        return max(matches, key=len) if matches else item

    def _apply_location_state(self, text):
        before = (
            dict(self.locations),
            {key: list(value) for key, value in self.location_history.items()},
            self.location_focus,
        )
        matches = [
            (match.group('item'), match.group('place'))
            for match in LOCATION_PUT.finditer(text)
        ]
        matches.extend(
            (match.group('item'), match.group('place'))
            for match in LOCATION_MOVE.finditer(text)
        )
        for raw_item, place in matches:
            item = self._canonical_location_item(raw_item)
            place = place.strip()
            if not item or not place:
                continue
            self.locations[item] = place
            self.location_history.setdefault(item, []).append(place)
            self.location_focus = item
        return (
            self.locations,
            self.location_history,
            self.location_focus,
        ) != before

    def _apply_purchase_state(self, text):
        matches = list(PURCHASE_UPDATE.finditer(text))
        if not matches:
            return False
        match = matches[-1]
        value = f'{match.group("quantity")}{match.group("item")}'
        self.update_fact(
            'purchase',
            value,
            source_kind='user_statement',
            text=text,
            turn=len(self.events) + 1,
        )
        if re.search(r"后来|改成|改买|决定", text):
            self.resolve_fact_conflict('purchase', 'new')
        return True

    def clarification(self, question):
        if re.search(r"来源|来自哪|谁告诉|谁说的|具体什么时间|现实时间|墙上时间|UTC|什么时候|哪一次更新|哪次更新|第几次|之前|原来|上一版|以前|上一个|上一次", question):
            return None
        if not self.conflicts:
            return None
        matched = [
            conflict for conflict in self.conflicts.values()
            if (conflict['entity'] in question
                or any(candidate in question for candidate in conflict['candidates']))
        ]
        selected = matched[0] if matched else next(iter(self.conflicts.values()))
        return selected['question']

    def resolve_conflicts(self, text):
        if not self.conflicts or not re.search(r"为准|不是", text):
            return 0
        resolved = 0
        for key, conflict in list(self.conflicts.items()):
            candidates = [
                candidate for candidate in conflict['candidates'] if candidate in text
            ]
            if not candidates:
                continue
            chosen = max(candidates, key=text.rfind)
            if conflict['entity_kind'] == 'role':
                self.roles[conflict['entity']] = chosen
                self.role_focus = chosen
            else:
                self.holders[conflict['entity']] = chosen
                self.holder_focus = chosen
            self.conflicts.pop(key, None)
            resolved += 1
        return resolved

    def _update_time(self, text):
        if not TIME_UPDATE.search(text):
            return False
        matches = TIME_VALUE.findall(text)
        if not matches:
            return False
        value = matches[-1]
        if value == self.time_value:
            return False
        previous = self.time_value
        if self.time_value is not None:
            self.time_history.append(self.time_value)
            del self.time_history[:-8]
        self.time_value = value
        self.append_ledger_event(
            'time.changed',
            {'old_value': previous, 'new_value': value},
            source='user_statement',
            idempotency_key=f'time:{self.ledger_event_count}:{source_digest(text)}',
        )
        return True

    def queue_proposals(self, text, spans, *, source_kind, source_receipt=None):
        if source_kind in TRUSTED_WRITE_SOURCES:
            raise ValueError('Trusted sources should apply memory directly')
        if source_kind not in SOURCE_LABELS:
            raise ValueError('Unsupported untrusted memory source')
        clone = copy.deepcopy(self)
        before = self.snapshot()
        clone.observe_spans(text, spans)
        next_id = max(
            (candidate.get('id', 0) for candidate in self.pending + self.decisions),
            default=0,
        ) + 1
        proposals = []
        for entity_kind, old_values, new_values in (
            ('role', before['roles'], clone.roles),
            ('item', before['holders'], clone.holders),
        ):
            for entity in sorted(set(old_values) | set(new_values)):
                old_value = old_values.get(entity)
                new_value = new_values.get(entity)
                if old_value == new_value:
                    continue
                proposal = {
                    'id': next_id,
                    'entity_kind': entity_kind,
                    'entity': entity,
                    'old_value': old_value,
                    'proposed_value': new_value,
                    'source_kind': source_kind,
                    'source_label': SOURCE_LABELS[source_kind],
                    'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
                    'session_id': self.session_id,
                    'source_text_sha256': source_digest(text),
                    'source_receipt': dict(source_receipt) if source_receipt else None,
                }
                ledger_event = self.append_ledger_event(
                    'candidate.queued',
                    proposal,
                    source=source_kind,
                    idempotency_key=(
                        f'candidate:{self.ledger_event_count}:{source_kind}:'
                        f'{source_digest(text)}:{entity_kind}:{entity}:{next_id}'
                    ),
                )
                proposal['ledger_event_id'] = ledger_event['event_id']
                proposal['ledger_event_hash'] = ledger_event['event_hash']
                proposals.append(proposal)
                self.pending.append(proposal)
                next_id += 1
        return proposals

    def confirm_pending(self, candidate_id):
        candidate = next(
            (item for item in self.pending if item['id'] == candidate_id),
            None,
        )
        if candidate is None:
            return False
        before = self.snapshot()
        event_count_before = len(self.events)
        values = self.roles if candidate['entity_kind'] == 'role' else self.holders
        current = values.get(candidate['entity'])
        if current not in {candidate['old_value'], candidate['proposed_value']}:
            self.pending.remove(candidate)
            decision = {
                **{
                    key: value for key, value in candidate.items()
                    if key not in {'ledger_event_id', 'ledger_event_hash'}
                },
                'status': 'stale',
                'candidate_event_id': candidate.get('ledger_event_id'),
            }
            ledger_event = self.append_ledger_event(
                'candidate.stale',
                decision,
                source='user_confirmation',
                idempotency_key=(
                    f'candidate:{candidate.get("ledger_event_id")}:stale'
                ),
            )
            decision['ledger_event_id'] = ledger_event['event_id']
            decision['ledger_event_hash'] = ledger_event['event_hash']
            self.decisions.append(decision)
            return False
        if candidate['proposed_value'] is not None:
            values[candidate['entity']] = candidate['proposed_value']
            if candidate['entity_kind'] == 'role':
                self.role_focus = candidate['proposed_value']
            else:
                self.holder_focus = candidate['proposed_value']
        else:
            values.pop(candidate['entity'], None)
        self._record_changes(before, '确认候选记忆。', source_kind='user_confirmation')
        self.pending.remove(candidate)
        decision = {
            **{
                key: value for key, value in candidate.items()
                if key not in {'ledger_event_id', 'ledger_event_hash'}
            },
            'status': 'accepted',
            'candidate_event_id': candidate.get('ledger_event_id'),
            'revision_event_ids': [
                event['ledger_event_id']
                for event in self.events[event_count_before:]
            ],
        }
        ledger_event = self.append_ledger_event(
            'candidate.accepted',
            decision,
            source='user_confirmation',
            idempotency_key=(
                f'candidate:{candidate.get("ledger_event_id")}:accepted'
            ),
        )
        decision['ledger_event_id'] = ledger_event['event_id']
        decision['ledger_event_hash'] = ledger_event['event_hash']
        self.decisions.append(decision)
        return True

    def reject_pending(self, candidate_id):
        candidate = next(
            (item for item in self.pending if item['id'] == candidate_id),
            None,
        )
        if candidate is None:
            return False
        self.pending.remove(candidate)
        decision = {
            **{
                key: value for key, value in candidate.items()
                if key not in {'ledger_event_id', 'ledger_event_hash'}
            },
            'status': 'rejected',
            'candidate_event_id': candidate.get('ledger_event_id'),
        }
        ledger_event = self.append_ledger_event(
            'candidate.rejected',
            decision,
            source='user_statement',
            idempotency_key=(
                f'candidate:{candidate.get("ledger_event_id")}:rejected'
            ),
        )
        decision['ledger_event_id'] = ledger_event['event_id']
        decision['ledger_event_hash'] = ledger_event['event_hash']
        self.decisions.append(decision)
        return True

    def pending_answer(self, question):
        if not re.search(r"待确认|候选记忆|未确认", question):
            return None
        if not self.pending:
            return '没有待确认记忆。'
        rows = []
        for candidate in self.pending[-8:]:
            action = '负责' if candidate['entity_kind'] == 'role' else '拿着'
            rows.append(
                f"第{candidate['id']}条：{candidate['entity']}由"
                f"{candidate['proposed_value']}{action}，来源{candidate['source_label']}"
            )
        return '；'.join(rows) + '。'

    def unknown_answer(self, question):
        if re.search(r"改得礼貌|改成礼貌|礼貌.*提醒|改成一句提醒", question):
            return None
        if UNKNOWN_DIRECT.search(question):
            return '我不知道，不能根据现有信息确认。'
        match = UNKNOWN_MEMORY.search(question)
        if match is not None:
            return f'我没有{match.group(1)}的{match.group(2)}记录，不能确认。'
        return None

    def undo(self):
        if not self.history:
            return False
        before = self.snapshot()
        self.restore(self.history.pop())
        self._record_changes(before, '撤回刚才的更新。', source_kind='user_undo')
        return True

    def observe_spans(self, text, spans):
        """Apply state updates from learned non-overlapping spans."""
        self.constraint_lifecycle.switch_scope(infer_topic_scope(
            text,
            self.constraint_lifecycle.current_scope,
        ))
        before = self.snapshot()
        self.resolve_conflicts(text)
        ordered = sorted(spans, key=lambda span: (span.start, span.end))
        self._update_time(text)
        self._apply_constraint_edits(text)
        triggers = [span for span in ordered if span.kind == 'trigger']
        people = [span for span in ordered if span.kind == 'person']
        tasks = [span for span in ordered if span.kind == 'task']
        items = [span for span in ordered if span.kind == 'item']

        def pronoun_before(position):
            clause = text[max(0, position - 12):position]
            return any(clause.rstrip().endswith(pronoun) for pronoun in PRONOUNS)

        def closest(before, after, end=False):
            values = [span for span in before if (span.end <= after if end else span.start >= after)]
            if not values:
                return None
            return max(values, key=lambda span: span.start) if end else min(values, key=lambda span: span.start)

        for trigger in triggers:
            value = text[trigger.start:trigger.end]
            if value in ('负责', '管', '还负责', '同时负责', '另外负责'):
                name = closest(people, trigger.start, end=True)
                task = closest(tasks, trigger.end, end=False)
                name_text = text[name.start:name.end] if name else (
                    self.role_focus if pronoun_before(trigger.start) else None
                )
                if name_text and task:
                    self.names.add(name_text)
                    self.roles[text[task.start:task.end]] = name_text
                    self.role_focus = name_text
            elif value in ('取消', '不再负责', '不再管'):
                for task in tasks:
                    if trigger.end <= task.start and task.start < trigger.end + 12:
                        self.roles.pop(text[task.start:task.end], None)
            elif value == '换成':
                end = min((index for index in range(trigger.end, len(text))
                           if text[index] in '。！？!?'), default=len(text))
                leading_name = closest(people, trigger.start, end=True)
                boundaries = [index for index in range(trigger.end, end) if text[index] in '、，,']
                starts = [trigger.end, *(index + 1 for index in boundaries)]
                stops = [*boundaries, end]
                updates = []
                for left, right in zip(starts, stops, strict=True):
                    name = next((span for span in people if left <= span.start < right), None)
                    task = next((span for span in tasks if left <= span.start < right), None)
                    name_text = text[name.start:name.end] if name else (
                        text[leading_name.start:leading_name.end] if leading_name else
                        self.role_focus if pronoun_before(trigger.start) else None
                    )
                    if name_text and task:
                        updates.append((name_text, text[task.start:task.end]))
                changed_names = {name for name, _ in updates}
                new_tasks = {task for _, task in updates}
                for task, name in tuple(self.roles.items()):
                    if name in changed_names and task not in new_tasks:
                        self.roles.pop(task)
                self.roles.update({task: name for name, task in updates})
                if updates:
                    self.role_focus = updates[-1][0]

        for trigger in triggers:
            value = text[trigger.start:trigger.end]
            if value in ('借给', '交给', '还给', '退回', '交回'):
                item = closest(items, trigger.start, end=True)
                holder = closest(people, trigger.end, end=False)
                holder_text = text[holder.start:holder.end] if holder else None
                if holder_text is None:
                    following = text[trigger.end:trigger.end + 2]
                    if any(following.startswith(pronoun) for pronoun in PRONOUNS):
                        holder_text = self.holder_focus
                if not item or not holder_text:
                    continue
                lender = closest(people, item.start, end=True)
                name = item_name(text[item.start:item.end])
                if value in ('借给', '交给') and lender:
                    if name not in self.lenders:
                        self.lenders[name] = text[lender.start:lender.end]
                self.holders[name] = holder_text
                self.holder_focus = holder_text
        self._apply_explicit_roles(text)
        self._apply_explicit_transfers(text)
        self._apply_location_state(text)
        if self.snapshot() != before:
            self.history.append(before)
            del self.history[:-8]
            self._record_changes(before, text)

    def observe(self, text):
        """Apply explicit assignments and transfers from one user turn."""
        self.constraint_lifecycle.switch_scope(infer_topic_scope(
            text,
            self.constraint_lifecycle.current_scope,
        ))
        if re.search(r"谁|什么|多少|哪里|哪一|吗|？|\?", text):
            if re.search(r"约束状态|状态\s*JSON", text):
                return
            before = self.snapshot()
            changed = self._apply_constraint_edits(text)
            changed = self._apply_location_state(text) or changed
            changed = self._apply_purchase_state(text) or changed
            if changed:
                self.history.append(before)
                del self.history[:-8]
                self._record_changes(before, text)
            return
        before = self.snapshot()
        self.resolve_conflicts(text)
        self._update_time(text)
        self._apply_constraint_edits(text)
        self._apply_purchase_state(text)
        for match in ROLE_ASSIGNMENT.finditer(text):
            name, task = match.groups()
            self.names.add(name)
            self.roles[task] = name
            self.role_focus = name

        for clause_match in CLAUSE.finditer(text):
            clause = clause_match.group().strip()
            if clause.endswith(("？", "?")) or "谁负责" in clause:
                continue
            if clause.startswith("取消"):
                for task in tuple(self.roles):
                    if task in clause:
                        self.roles.pop(task, None)
                continue
            mentioned = [name for name in sorted(self.names, key=len, reverse=True) if name in clause]
            if len(mentioned) != 1:
                continue
            name = mentioned[0]
            remainder = UPDATE_PREFIX.sub("", clause.replace(name, "", 1).strip())
            if remainder.startswith("负责"):
                remainder = remainder[2:]
            if remainder in self.roles:
                self.roles[remainder] = name

        for match in TRANSFER.finditer(text):
            lender, value, holder = match.groups()
            item = item_name(value)
            if not item:
                continue
            self.names.update((lender, holder))
            if item not in self.lenders:
                self.lenders[item] = lender
            self.holders[item] = holder
            self.holder_focus = holder

        for match in RETURN.finditer(text):
            value, holder = match.groups()
            item = item_name(value)
            if item and holder in self.names:
                self.holders[item] = holder
                self.holder_focus = holder
        self._apply_explicit_roles(text)
        self._apply_explicit_transfers(text)
        self._apply_location_state(text)
        if self.snapshot() != before:
            self.history.append(before)
            del self.history[:-8]
            self._record_changes(before, text)

    def latest_event(self, question=None):
        events = self.events
        if question is not None:
            matched = [event for event in events if event['entity'] in question]
            if matched:
                events = matched
        return events[-1] if events else None

    def historical_answer(self, question):
        if "负责什么" in question or "任务" in question:
            people = {
                value
                for event in self.events
                if event['entity_kind'] == 'role'
                for value in (event['old_value'], event['new_value'])
                if value is not None
            }
            person = next((name for name in people if name in question), None)
            if person is not None:
                prior = [
                    event for event in self.events
                    if event['entity_kind'] == 'role'
                    and event['old_value'] == person
                    and event['new_value'] != person
                ]
                if prior:
                    return f"{prior[-1]['entity']}。"
        event = self.latest_event(question)
        if event is not None and event['old_value'] is not None:
            return f"{event['old_value']}。"
        return None

    def answer(self, question):
        """Return an answer only when an explicit current-state query matches."""
        if re.search(r"约束生命周期|lifecycle", question, re.IGNORECASE):
            return json.dumps(
                self.constraint_lifecycle.snapshot(),
                ensure_ascii=False,
                sort_keys=True,
            )
        if re.search(r"事实证据|fact\s*evidence", question, re.IGNORECASE):
            return json.dumps(
                self.fact_records,
                ensure_ascii=False,
                sort_keys=True,
            )
        if re.search(r"事件账本|event\s*ledger|ledger\s*JSON", question, re.IGNORECASE):
            return json.dumps(
                {
                    'events': self.ledger_events,
                    'head_hash': self.ledger_head_hash,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        for fact, conflict in self.fact_conflicts.items():
            if fact in question:
                return conflict['question']
        if re.search(r"约束状态|状态\s*JSON", question):
            return self.constraint_state().json()
        if PURCHASE_QUERY.search(question) and self.facts.get('purchase'):
            return f"{self.facts['purchase']}。"
        if PURCHASE_UPDATE.search(question) and self.facts.get('purchase'):
            return f"你原本要买{self.facts['purchase']}。"
        location = LOCATION_QUERY.search(question)
        if location is not None:
            item = self._canonical_location_item(location.group('item'))
            if item in self.locations:
                return f'{self.locations[item]}。'
        if (
            LOCATION_FALLBACK_QUERY.search(question)
            and self.location_focus is not None
            and self.location_history.get(self.location_focus)
        ):
            return f'{self.location_history[self.location_focus][0]}。'
        if (
            self.time_history
            and re.search(r"最早.*时间|最初.*时间|原来的时间|之前的时间", question)
        ):
            return f'{self.time_history[0]}。'
        if (
            self.time_value is not None
            and not TIME_OR_PLACE_QUERY.search(question)
            and not re.search(r"过去.*现在.*计划|这句话是在说", question)
        ):
            if PURE_TIME_QUERY.search(question) or TIME_UPDATE.search(question):
                return f"{self.time_value}。"
        pending = self.pending_answer(question)
        if pending is not None:
            return pending
        unknown = self.unknown_answer(question)
        if unknown is not None:
            return unknown
        event = self.latest_event(question)
        if re.search(r"来源|来自哪|谁告诉|谁说的", question):
            return f"{event['source_label']}。" if event else None
        if re.search(r"具体什么时间|现实时间|墙上时间|UTC", question):
            return f"{event['recorded_at_utc']}。" if event else None
        if re.search(r"什么时候|哪一次更新|哪次更新|第几次", question):
            return f"{event['time_label']}。" if event else None
        if "谁不再负责" in question:
            task_match = re.search(r"原来的(.{1,12})", question)
            task = task_match.group(1).strip('。！？!?') if task_match else ''
            matching = [
                event for event in self.events
                if event.get('entity_kind') == 'role'
                and event.get('entity') == task
                and event.get('old_value') is not None
                and event.get('new_value') != event.get('old_value')
            ]
            if matching:
                return f"{matching[-1]['old_value']}。"
        if re.search(r"之前|原来|上一版|以前|上一个|上一次", question):
            return self.historical_answer(question)
        clarification = self.clarification(question)
        if clarification is not None:
            return clarification

        if "复述" in question and self.roles:
            return '，'.join(f'{name}{task}' for task, name in self.roles.items()) + '。'
        if "负责什么" in question:
            focus_requested = any(pronoun in question for pronoun in PRONOUNS)
            matching = [
                (task, name) for task, name in self.roles.items()
                if name in question or (focus_requested and name == self.role_focus)
            ]
            if matching:
                return "，".join(f"{name}{task}" for task, name in matching) + "。"
        if "谁负责" in question or "谁做什么" in question or "分工" in question:
            if not self.roles:
                return None
            return "，".join(f"{name}{task}" for task, name in self.roles.items()) + "。"

        if re.search(r"最初是谁交给|最早是谁交给", question):
            item = next(
                (name for name in sorted(self.lenders, key=len, reverse=True)
                 if name in question),
                None,
            )
            if item is not None:
                return f"{self.lenders[item]}。"
        hypothetical = re.search(r"如果.*?把(.{1,18}?)(?:还给|退回|交回)([\u4e00-\u9fff]{2})", question)
        if hypothetical is not None:
            return f"{hypothetical.group(2)}。"
        for item in sorted(self.holders, key=len, reverse=True):
            if item not in question:
                continue
            if "谁借出" in question or "谁交给" in question:
                value = self.lenders.get(item)
                return f"{value}。" if value else None
            if "谁拿" in question or "谁保管" in question or "在谁" in question:
                return f"{self.holders[item]}。"
        return None
