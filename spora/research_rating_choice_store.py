"""Persist a rating choice and its one-time exception in the same transaction."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pickle import UnpicklingError
from pathlib import Path
import sqlite3

import torch

from spora.research_numeric_conditions import NumericInterval
from spora.research_numeric_exceptions import NumericExceptionState
from spora.research_numeric_preference import CandidateVerdict, RequirementStrength


CAPACITY = 32
SCHEMA = 1


@dataclass(frozen=True)
class Review:
    name: str
    rule: int
    evidence: int
    exception_tick: int | None = None


@dataclass(frozen=True)
class Selection:
    slot: int
    tick: int
    used_exception: bool
    rule: int
    evidence: int


class RatingChoices:
    def __init__(self):
        self.state = NumericExceptionState(CAPACITY, 1)
        self.names = []
        self.tick = 0
        self.selection = None

    def _slot(self, name):
        if name not in self.names:
            raise ValueError(f'尚未登记候选「{name}」。')
        return self.names.index(name)

    def record_score(self, name, points):
        if not name or len(name) > 64 or any(ord(char) < 32 for char in name):
            raise ValueError('候选名称须为 1 至 64 个可显示字符。')
        if points is not None:
            self._require_points(points)
        if name not in self.names:
            if len(self.names) >= CAPACITY:
                raise ValueError(f'本档案最多登记 {CAPACITY} 个不同候选。')
            self.names.append(name)
        observation = self.state.observations
        self.tick += 1
        if points is None:
            observation.unverified(self._slot(name), 0, self.tick)
        else:
            observation.record(self._slot(name), 0, NumericInterval(points, points), self.tick)

    @staticmethod
    def _require_points(points):
        if type(points) is not int or not 0 <= points <= 5000:
            raise ValueError('评分须在 0 至 5 分之间。')

    def set_requirement(self, points, strength):
        self._require_points(points)
        self.tick += 1
        self.state.revise(0, self.tick, threshold=points, strength=strength)

    def review(self, name):
        slot = self._slot(name)
        return Review(name, int(self.state.revised_at[0]),
                      int(self.state.observations.evidence.checked_at[slot, 0]),
                      int(self.state.exception_tick[slot, 0]))

    def matches(self, review):
        current = self.review(review.name)
        return (current.rule, current.evidence) == (review.rule, review.evidence) and (
            review.exception_tick is None or current.exception_tick == review.exception_tick
        )

    def verdict(self, name):
        return self.state.assess_candidate(self._slot(name), 0)

    def has_exception(self, name):
        return self.state.has_exception(self._slot(name), 0)

    def exception_review(self, name):
        if self.verdict(name) not in (CandidateVerdict.BLOCKED, CandidateVerdict.PREFERENCE_MISSED,
                                     CandidateVerdict.NEEDS_CLARIFICATION):
            raise ValueError('这次例外需要已核实且低于门槛的评分。')
        if self.has_exception(name):
            raise ValueError('这家已有可用的一次例外，可直接使用 /选择候选。')
        return self.review(name)

    def authorize(self, review):
        slot = self._slot(review.name)
        tick = self.tick + 1
        if not self.matches(review) or self.has_exception(review.name) or not self.state.authorize(
                slot, 0, tick, rule_revision=review.rule, evidence_revision=review.evidence):
            raise ValueError('要求或评分证据已变化，或本次例外已获确认。请重新核对。')
        self.tick = tick

    def choose(self, name):
        slot = self._slot(name)
        review = self.review(name)
        prior = self.selection
        if (prior is not None and prior.slot == slot and (prior.rule, prior.evidence) ==
                (review.rule, review.evidence) and not self.has_exception(name)):
            return prior, False
        verdict = self.verdict(name)
        use_exception = self.has_exception(name)
        if verdict in (CandidateVerdict.NEEDS_EVIDENCE, CandidateVerdict.NEEDS_CLARIFICATION):
            if not use_exception:
                raise ValueError('仍须核实评分或澄清评分要求，本次选择未登记。')
        if verdict == CandidateVerdict.BLOCKED and not use_exception:
            raise ValueError('评分低于硬性门槛，可先提出并确认只对这个候选的一次例外。')
        tick = self.tick + 1
        if use_exception and not self.state.consume(slot, 0, tick):
            raise ValueError('一次例外已失效，请重新核对。')
        self.tick = tick
        self.selection = Selection(slot, tick, use_exception, review.rule, review.evidence)
        return self.selection, True

    def describe(self, name):
        slot = self._slot(name)
        observed = self.state.observations
        evidence = observed.evidence
        known = int(evidence.observed_at[slot, 0]) >= 0
        current = known and (int(evidence.checked_at[slot, 0]) == int(evidence.observed_at[slot, 0]))
        prior_score = int(observed.bounds[slot, 0, 0]) if known else None
        strength = RequirementStrength(int(self.state.strength[0]))
        return dict(name=name, score=prior_score if current else None, previous_score=prior_score,
                    threshold=int(self.state.threshold[0]) if strength != RequirementStrength.ABSENT else None,
                    strength=strength.name, verdict=self.verdict(name).name, exception=self.has_exception(name))

    def payload(self):
        buffer = BytesIO()
        torch.save(self.state.state_dict(), buffer)
        selection = vars(self.selection) if self.selection is not None else None
        return json.dumps(dict(tick=self.tick, names=self.names, selection=selection), ensure_ascii=False), buffer.getvalue()

    @classmethod
    def restore(cls, metadata, blob):
        try:
            obj = cls()
            saved = json.loads(metadata)
            obj.names = saved['names']
            obj.tick = saved['tick']
            selection = saved['selection']
            if (not isinstance(obj.names, list) or len(obj.names) > CAPACITY
                    or not all(isinstance(name, str) and name for name in obj.names)
                    or len(set(obj.names)) != len(obj.names) or type(obj.tick) is not int or obj.tick < 0):
                raise ValueError('候选状态的地址或时间无效。')
            if selection is not None:
                obj.selection = Selection(**selection)
                if not 0 <= obj.selection.slot < len(obj.names) or not 0 <= obj.selection.tick <= obj.tick:
                    raise ValueError('已保存候选的地址或时间无效。')
            obj.state.load_state_dict(torch.load(BytesIO(blob), map_location='cpu', weights_only=True))
            return obj
        except (EOFError, UnpicklingError, TypeError, KeyError, RuntimeError, ValueError) as error:
            raise ValueError('评分档案无法加载。') from error


class RatingChoiceStore:
    def __init__(self, path: Path, binding: str):
        self.connection = sqlite3.connect(path, isolation_level=None, timeout=5)
        try:
            self.connection.execute('PRAGMA journal_mode=WAL')
            self.connection.execute('PRAGMA synchronous=FULL')
            with self.connection:
                self.connection.execute('BEGIN IMMEDIATE')
                self.connection.execute('''CREATE TABLE IF NOT EXISTS rating_state (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), schema INTEGER NOT NULL,
                    binding TEXT NOT NULL, metadata TEXT NOT NULL, state BLOB NOT NULL, digest TEXT NOT NULL)''')
                header = self.connection.execute('SELECT schema,binding FROM rating_state').fetchone()
                if header is None:
                    metadata, state = RatingChoices().payload()
                    self.connection.execute('INSERT INTO rating_state VALUES (1,?,?,?,?,?)',
                                            (SCHEMA, binding, metadata, state, self._digest(metadata, state)))
                elif header != (SCHEMA, binding):
                    raise ValueError('评分档案属于其他模型配置或版本。')
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    @staticmethod
    def _digest(metadata, blob):
        return sha256(metadata.encode('utf-8') + b'\x00' + blob).hexdigest()

    def read(self):
        metadata, blob, digest = self.connection.execute(
            'SELECT metadata,state,digest FROM rating_state WHERE singleton=1').fetchone()
        if self._digest(metadata, blob) != digest:
            raise ValueError('评分档案校验失败。')
        return RatingChoices.restore(metadata, blob)

    def update(self, operation):
        with self.connection:
            self.connection.execute('BEGIN IMMEDIATE')
            state = self.read()
            previous = state.tick
            result = operation(state)
            if state.tick != previous:
                metadata, blob = state.payload()
                self.connection.execute('UPDATE rating_state SET metadata=?,state=?,digest=? WHERE singleton=1',
                                        (metadata, blob, self._digest(metadata, blob)))
            return result
