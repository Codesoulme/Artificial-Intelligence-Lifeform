"""Handle the explicit rating workflow in the versioned SPORA chat."""

from decimal import Decimal, InvalidOperation
import re

from spora.research_numeric_preference import CandidateVerdict, RequirementStrength
from spora.research_rating_choice_store import Review


HELP = ('评分工作区：/评分 候选 | 分数（查不到时写未知），'
        '/评分要求 必须或最好 | 最低分，/评估候选 候选。'
        '/例外 候选提出一次例外，/确认例外 候选确认，'
        '/选择候选 候选登记选择，/已选候选 查看登记。')
LOCAL_WAIVER = re.compile(
    r'(?P<name>[^，。；！？,!?]{1,64}?)的?评分(?:低一点|差一点|略低)(?:也行|也可以|没关系|无所谓)[。！!]?'
)
DECIMAL = re.compile(r'\d+(?:\.\d{1,3})?')
NEAR = {'这家', '这一家'}
VERDICTS = {
    CandidateVerdict.UNCONSTRAINED.name: '尚无评分门槛',
    CandidateVerdict.SATISFIED.name: '达到门槛',
    CandidateVerdict.PREFERENCE_MISSED.name: '低于偏好，仍可权衡',
    CandidateVerdict.PREFERENCE_UNVERIFIED.name: '评分未核实，无法判断是否符合偏好',
    CandidateVerdict.BLOCKED.name: '低于硬性门槛',
    CandidateVerdict.NEEDS_EVIDENCE.name: '需重新核实评分',
    CandidateVerdict.NEEDS_CLARIFICATION.name: '需明确评分要求的力度',
}


def points(raw):
    if not DECIMAL.fullmatch(raw):
        raise ValueError('评分须为 0 至 5 的数字，最多三位小数。')
    try:
        value = Decimal(raw)
    except InvalidOperation as error:
        raise ValueError('评分格式无效。') from error
    if not 0 <= value <= 5:
        raise ValueError('评分须为 0 至 5 的数字。')
    return int(value * 1000)


def split_fields(raw):
    items = [field.strip() for field in raw.split('|')]
    if len(items) != 2 or any(not field for field in items):
        raise ValueError('请用 | 分隔名称或力度与评分。')
    return items


class RatingChoiceCommands:
    def __init__(self, store):
        self.store = store
        self.reset()

    def reset(self):
        self.focus = None
        self.pending = None

    @staticmethod
    def answer(kind, answer, **data):
        return dict(kind=kind, answer=answer, **data)

    def propose(self, name):
        self.reset()
        state = self.store.read()
        self.pending = state.exception_review(name)
        self.focus = self.pending
        return self.answer('rating_proposal',
                           f'只给「{name}」当前评分一次例外吗？输入 /确认例外 {name}。',
                           candidate=name)

    def dispatch(self, line):
        command, _, raw = line.partition(' ')
        raw = raw.strip()
        if command == '/评分':
            name, value = split_fields(raw)
            score = None if value == '未知' else points(value)
            self.store.update(lambda state: state.record_score(name, score))
            return self.answer('rating_observed', f'已登记「{name}」的本次评分证据。', candidate=name)
        if command == '/评分要求':
            level, minimum = split_fields(raw)
            choices = {'必须': RequirementStrength.MANDATORY, '最好': RequirementStrength.PREFERRED}
            if level not in choices:
                raise ValueError('评分要求请输入「必须」或「最好」。')
            minimum = points(minimum)
            self.store.update(lambda state: state.set_requirement(minimum, choices[level]))
            return self.answer('rating_requirement', f'已登记评分要求为「{level}」至少 {minimum / 1000:g} 分。')
        if command == '/评估候选':
            self.reset()
            if not raw:
                raise ValueError('请指定候选名称。')
            state = self.store.read()
            view = state.describe(raw)
            self.focus = state.review(raw)
            self.pending = None
            score = '未知' if view['score'] is None else f"{view['score'] / 1000:g} 分"
            suffix = '，有一次已确认的例外' if view['exception'] else ''
            return self.answer('rating_review', f'「{raw}」评分{score}，{VERDICTS[view["verdict"]]}{suffix}。',
                               **view)
        if command == '/例外':
            return self.propose(raw)
        if command == '/确认例外':
            pending = self.pending
            if pending is None or pending.name != raw:
                raise ValueError('请先提出这个候选的例外，再用其全名确认。')
            self.pending = None
            self.store.update(lambda state: state.authorize(pending))
            return self.answer('rating_authorized', f'已确认只给「{raw}」一次评分例外。', candidate=raw)
        if command == '/选择候选':
            selection, changed = self.store.update(lambda state: state.choose(raw))
            self.reset()
            suffix = '，已用掉这次评分例外' if selection.used_exception and changed else ''
            prefix = '已登记选择' if changed else '这次选择已经登记'
            return self.answer('rating_selected', f'{prefix}「{raw}」{suffix}。', candidate=raw,
                               tick=selection.tick, used_exception=selection.used_exception, repeated=not changed)
        if line == '/已选候选':
            state = self.store.read()
            if state.selection is None:
                return self.answer('rating_selected_status', '还没有登记候选选择。', candidate=None)
            selection = state.selection
            name = state.names[selection.slot]
            current = state.matches(Review(name, selection.rule, selection.evidence))
            suffix = '' if current else '，此后评分要求或证据已变化'
            return self.answer('rating_selected_status', f'上次登记的选择是「{name}」{suffix}。',
                               candidate=name, tick=selection.tick, current=current,
                               used_exception=selection.used_exception)
        match = LOCAL_WAIVER.fullmatch(line)
        if match:
            name = match['name']
            if name in NEAR:
                if self.focus is None or not self.store.read().matches(self.focus):
                    self.reset()
                    return self.answer('rating_clarify', '请先用 /评估候选 指定当前讨论的候选。')
                name = self.focus.name
                self.pending = self.store.read().exception_review(name)
                if self.pending != self.focus:
                    self.reset()
                    return self.answer('rating_clarify', '评分或要求已变化，请重新评估这个候选。')
                return self.answer('rating_proposal',
                                   f'只给「{name}」当前评分一次例外吗？输入 /确认例外 {name}。', candidate=name)
            if name in self.store.read().names:
                return self.propose(name)
        self.reset()
        return None
