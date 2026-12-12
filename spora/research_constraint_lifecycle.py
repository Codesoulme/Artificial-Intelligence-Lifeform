"""Topic-scoped constraint lifecycle graph for multi-turn instruction following."""

from dataclasses import dataclass, field
import uuid

from .research_constraint_state import ConstraintState


ACTIVE = 'active'
SUPERSEDED = 'superseded'
REVOKED = 'revoked'
EXPIRED = 'expired'
SUSPENDED = 'suspended'


@dataclass
class ConstraintLifecycleState:
    records: dict[str, dict] = field(default_factory=dict)
    active: dict[str, dict[str, str]] = field(default_factory=dict)
    suspended: dict[str, dict[str, str]] = field(default_factory=dict)
    exceptions: dict[str, dict[str, dict]] = field(default_factory=dict)
    current_scope: str | None = 'conversation'

    def add(self, scope, family, value, *, turn=0, predecessor=None, condition=None):
        if not scope or not family:
            raise ValueError('Scope and family are required')
        constraint_id = uuid.uuid4().hex
        self.records[constraint_id] = {
            'id': constraint_id,
            'scope': scope,
            'family': family,
            'value': value,
            'status': ACTIVE,
            'created_turn': int(turn),
            'updated_turn': int(turn),
            'supersedes': predecessor,
            'condition': dict(condition) if condition is not None else None,
        }
        self.active.setdefault(scope, {})[family] = constraint_id
        return constraint_id

    def amend(self, scope, family, value, *, turn=0, condition=None):
        previous = self.active.get(scope, {}).get(family)
        if previous is None:
            return self.add(scope, family, value, turn=turn)
        record = self.records[previous]
        record['status'] = SUPERSEDED
        record['updated_turn'] = int(turn)
        return self.add(
            scope,
            family,
            value,
            turn=turn,
            predecessor=previous,
            condition=condition,
        )

    def revoke(self, scope, family, *, turn=0):
        constraint_id = self.active.get(scope, {}).get(family)
        if constraint_id is None:
            return False
        record = self.records[constraint_id]
        record['status'] = REVOKED
        record['updated_turn'] = int(turn)
        del self.active[scope][family]
        if not self.active[scope]:
            del self.active[scope]
        return True

    def suspend_scope(self, scope, *, turn=0):
        ids = list(self.active.get(scope, {}).values())
        for constraint_id in ids:
            self.records[constraint_id]['status'] = SUSPENDED
            self.records[constraint_id]['updated_turn'] = int(turn)
        if ids:
            self.suspended[scope] = dict(self.active[scope])
        self.active.pop(scope, None)
        return len(ids)

    def resume_scope(self, scope, *, turn=0):
        ids = self.suspended.pop(scope, {})
        for constraint_id in ids.values():
            self.records[constraint_id]['status'] = ACTIVE
            self.records[constraint_id]['updated_turn'] = int(turn)
        if ids:
            self.active.setdefault(scope, {}).update(ids)
        return len(ids)

    def add_exception(self, scope, family, value, *, turn=0):
        self.exceptions.setdefault(scope, {})[family] = {
            'scope': scope,
            'family': family,
            'value': value,
            'status': ACTIVE,
            'created_turn': int(turn),
        }

    def consume_exceptions(self, scope, *, turn=0):
        records = self.exceptions.pop(scope, {})
        for record in records.values():
            record['status'] = EXPIRED
            record['updated_turn'] = int(turn)
        return len(records)

    def expire_scope(self, scope, *, turn=0):
        ids = list(self.active.get(scope, {}).values())
        suspended_ids = list(self.suspended.get(scope, {}).values())
        exception_records = list(self.exceptions.get(scope, {}).values())
        for constraint_id in ids:
            record = self.records[constraint_id]
            record['status'] = EXPIRED
            record['updated_turn'] = int(turn)
        self.active.pop(scope, None)
        self.suspended.pop(scope, None)
        for constraint_id in suspended_ids:
            self.records[constraint_id]['status'] = EXPIRED
            self.records[constraint_id]['updated_turn'] = int(turn)
        self.exceptions.pop(scope, None)
        for record in exception_records:
            record['status'] = EXPIRED
            record['updated_turn'] = int(turn)
        return len(ids) + len(suspended_ids) + len(exception_records)

    def switch_scope(self, scope):
        self.current_scope = scope

    def active_records(self, scope=None):
        scope = self.current_scope if scope is None else scope
        if scope is None:
            return []
        return [
            self.records[constraint_id]
            for constraint_id in self.active.get(scope, {}).values()
        ]

    def compile_constraints(self, scope=None, *, facts=None, include_exceptions=True):
        state = ConstraintState()
        for record in self.active_records(scope):
            if not condition_met(record.get('condition'), facts or {}):
                continue
            state.add(record['family'], record['value'])
        if include_exceptions:
            target_scope = self.current_scope if scope is None else scope
            for record in self.exceptions.get(target_scope, {}).values():
                if record['family'] in state.active:
                    state.active[record['family']] = record['value']
                else:
                    state.add(record['family'], record['value'])
        return state

    def snapshot(self):
        return {
            'records': {
                key: dict(value) for key, value in self.records.items()
            },
            'active': {
                scope: dict(values) for scope, values in self.active.items()
            },
            'suspended': {
                scope: dict(values) for scope, values in self.suspended.items()
            },
            'exceptions': {
                scope: {family: dict(value) for family, value in values.items()}
                for scope, values in self.exceptions.items()
            },
            'current_scope': self.current_scope,
        }

    def restore(self, snapshot):
        self.records = {
            key: dict(value) for key, value in snapshot['records'].items()
        }
        self.active = {
            scope: dict(values) for scope, values in snapshot['active'].items()
        }
        self.suspended = {
            scope: dict(values) for scope, values in snapshot.get('suspended', {}).items()
        }
        self.exceptions = {
            scope: {family: dict(value) for family, value in values.items()}
            for scope, values in snapshot.get('exceptions', {}).items()
        }
        self.current_scope = snapshot.get('current_scope')


def condition_met(condition, facts):
    if condition is None:
        return True
    key = condition.get('fact')
    operator = condition.get('op', 'eq')
    expected = condition.get('value')
    actual = facts.get(key)
    if operator == 'eq':
        return actual == expected
    if operator == 'ne':
        return actual != expected
    if operator == 'in':
        return actual in expected
    raise ValueError(f'Unknown constraint condition operator {operator}')
