"""Append-only provenance events for bounded revision memory."""

from dataclasses import dataclass
import hashlib


@dataclass(frozen=True)
class RevisionEvent:
    sequence: int
    update: int
    key: str
    entity_kind: str
    entity: str
    operation: str
    old_value: str | None
    new_value: str | None
    source_kind: str
    source_label: str
    time_label: str
    source_text_sha256: str
    undo_of: int | None = None

    def as_dict(self):
        return {
            'sequence': self.sequence,
            'update': self.update,
            'key': self.key,
            'entity_kind': self.entity_kind,
            'entity': self.entity,
            'operation': self.operation,
            'old_value': self.old_value,
            'new_value': self.new_value,
            'source_kind': self.source_kind,
            'source_label': self.source_label,
            'time_label': self.time_label,
            'source_text_sha256': self.source_text_sha256,
            'undo_of': self.undo_of,
        }


def entity_key(entity_kind, entity):
    if entity_kind not in {'role', 'item'} or not entity:
        raise ValueError('Invalid revision event entity')
    return f'{entity_kind}:{entity}'


def source_digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def make_event(sequence, update, entity_kind, entity, old_value, new_value, *, source_kind, text, undo_of=None):
    if sequence < 1 or update < 1 or old_value == new_value:
        raise ValueError('Invalid revision event transition')
    if source_kind not in {'user_statement', 'user_undo'}:
        raise ValueError('Unsupported revision event source')
    if source_kind == 'user_undo':
        operation = 'undo'
        source_label = '你刚才的撤回指令'
    else:
        if entity_kind == 'role':
            operation = (
                'assign_role' if old_value is None
                else 'remove_role' if new_value is None
                else 'update_role'
            )
        else:
            operation = (
                'assign_holder' if old_value is None
                else 'release_item' if new_value is None
                else 'update_holder'
            )
        source_label = f'你在第{update}次更新中告诉我的'
    return RevisionEvent(
        sequence=sequence,
        update=update,
        key=entity_key(entity_kind, entity),
        entity_kind=entity_kind,
        entity=entity,
        operation=operation,
        old_value=old_value,
        new_value=new_value,
        source_kind=source_kind,
        source_label=source_label,
        time_label=f'第{update}次更新',
        source_text_sha256=source_digest(text),
        undo_of=undo_of,
    )
