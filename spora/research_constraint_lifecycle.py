"""Topic-scoped constraint lifecycle graph for multi-turn instruction following."""

from dataclasses import dataclass, field
import uuid

from .research_constraint_state import ConstraintState


ACTIVE = 'active'
SUPERSEDED = 'superseded'
REVOKED = 'revoked'
EXPIRED = 'expired'


@dataclass
class ConstraintLifecycleState:
    records: dict[str, dict] = field(default_factory=dict)
    active: dict[str, dict[str, str]] = field(default_factory=dict)
    current_scope: str | None = None

    def add(self, scope, family, value, *, turn=0, predecessor=None):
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
        }
        self.active.setdefault(scope, {})[family] = constraint_id
        return constraint_id

    def amend(self, scope, family, value, *, turn=0):
        previous = self.active.get(scope, {}).get(family)
        if previous is None:
            return self.add(scope, family, value, turn=turn)
        record = self.records[previous]
        record['status'] = SUPERSEDED
        record['updated_turn'] = int(turn)
        return self.add(scope, family, value, turn=turn, predecessor=previous)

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

    def expire_scope(self, scope, *, turn=0):
        ids = list(self.active.get(scope, {}).values())
        for constraint_id in ids:
            record = self.records[constraint_id]
            record['status'] = EXPIRED
            record['updated_turn'] = int(turn)
        self.active.pop(scope, None)
        return len(ids)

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

    def compile_constraints(self, scope=None):
        state = ConstraintState()
        for record in self.active_records(scope):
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
            'current_scope': self.current_scope,
        }

    def restore(self, snapshot):
        self.records = {
            key: dict(value) for key, value in snapshot['records'].items()
        }
        self.active = {
            scope: dict(values) for scope, values in snapshot['active'].items()
        }
        self.current_scope = snapshot.get('current_scope')
