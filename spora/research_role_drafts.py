"""Session-local, revisable drafts for independent role fast weights."""

from dataclasses import dataclass
from uuid import uuid4

from .research_role_working_state import RoleWorkingState


@dataclass(frozen=True)
class RoleDraft:
    handle: str
    required: tuple[str, ...]
    changes: RoleWorkingState

    @property
    def missing(self):
        staged = dict(self.changes.entries)
        return tuple(role for role in self.required if role not in staged)


class RoleDraftBook:
    """Keep draft tensors apart from the confirmed state exposed to generation."""

    def __init__(self):
        self.confirmed = RoleWorkingState()
        self.pending = None

    def _current(self, handle):
        if self.pending is None or handle != self.pending.handle:
            raise ValueError('这份地点草案已经关闭或有新版本。')
        return self.pending

    def begin(self, roles):
        if self.pending is not None:
            raise ValueError('已有地点草案，请先提交或撤回。')
        roles = tuple(roles)
        if len(roles) != 2 or len(set(roles)) != 2 or any(not isinstance(role, str) or not role.strip() for role in roles):
            raise ValueError('地点草案需要两个不同的动作。')
        if len(set(dict(self.confirmed.entries)) | set(roles)) > 5:
            raise ValueError('本轮地点记忆最多容纳五个动作。')
        self.pending = RoleDraft(uuid4().hex, roles, RoleWorkingState())
        return self.pending

    def stage(self, handle, changes):
        draft = self._current(handle)
        if not changes or changes.keys() - set(draft.required):
            raise ValueError('补写地点须属于当前草案。')
        self.pending = RoleDraft(uuid4().hex, draft.required, draft.changes.update(changes))
        return self.pending

    def confirm(self, handle, *, one_role=None):
        draft = self._current(handle)
        if one_role is not None and one_role not in draft.required:
            raise ValueError('该动作不在当前草案中。')
        selected = draft.required if one_role is None else (one_role,)
        buffered = dict(draft.changes.entries)
        if set(selected) - buffered.keys():
            return ()
        updated = self.confirmed.update({role: buffered[role] for role in selected})
        remaining = tuple(role for role in draft.required if role not in selected)
        pending = (RoleDraft(uuid4().hex, remaining, RoleWorkingState(
            tuple((role, buffered[role]) for role in remaining if role in buffered))) if remaining else None)
        self.confirmed, self.pending = updated, pending
        return selected

    def retract(self, handle):
        self._current(handle)
        self.pending = None
