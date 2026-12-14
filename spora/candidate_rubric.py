"""Auditable candidate-quality rubric for seed preference data."""

from spora.conversation_metrics import repetition_metrics
from spora.dialogue_style import assistant_boilerplate


GENERIC_MARKERS = (
    '请随时告诉我',
    '我会尽力',
    '为您提供帮助',
    '建议您',
    '人工智能作为工具',
    '最终决策权',
    '专业和诚恳',
    '遵守相关法律法规',
)
REFUSAL_MARKERS = (
    '对不起，我还没有学会',
    '我还没学会这些知识',
    '无法直接回答',
    '不能直接回答',
    '我是一个AI助手',
)
SELF_CHOICE_MARKERS = (
    '我想',
    '我愿意',
    '我会选择',
    '我更倾向',
    '我希望',
    '我决定',
)


def _normalize(text):
    return ''.join(
        character.lower()
        for character in text
        if character.isalnum()
    )


def _bigrams(text):
    normalized = _normalize(text)
    return {
        normalized[index:index + 2]
        for index in range(max(0, len(normalized) - 1))
    }


def score_candidate(question, candidate, *, self_state=False):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Question must be nonempty text')
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError('Candidate must be nonempty text')
    if type(self_state) is not bool:
        raise ValueError('Self-state flag must be boolean')
    question_grams = _bigrams(question)
    candidate_grams = _bigrams(candidate)
    overlap = (
        len(question_grams & candidate_grams) / len(question_grams)
        if question_grams
        else 0.0
    )
    boilerplate = assistant_boilerplate(candidate)
    repetition = repetition_metrics(candidate)
    generic_hits = [
        marker for marker in GENERIC_MARKERS
        if marker in candidate
    ]
    refusal_hits = [
        marker for marker in REFUSAL_MARKERS
        if marker in candidate
    ]
    choice_hits = [
        marker for marker in SELF_CHOICE_MARKERS
        if marker in candidate
    ]
    characters = len(''.join(candidate.split()))
    length_score = (
        -2.0
        if characters < 12
        else 1.0
        if 20 <= characters <= 180
        else 0.0
    )
    score = (
        4.0 * overlap
        + length_score
        - 6.0 * boilerplate['assistant_boilerplate']
        - 12.0 * repetition['direct_loop']
        - 8.0 * repetition['repeated_4gram_fraction']
        - 1.5 * min(3, len(generic_hits))
        - 2.5 * min(2, len(refusal_hits))
        + (0.75 if self_state and choice_hits else 0.0)
    )
    return {
        'score': score,
        'question_overlap': overlap,
        'characters': characters,
        'boilerplate_markers': boilerplate['assistant_boilerplate_markers'],
        'generic_markers': generic_hits,
        'refusal_markers': refusal_hits,
        'self_choice_markers': choice_hits,
        **repetition,
    }


def candidate_difference(question, chosen, rejected, *, self_state=False):
    chosen_score = score_candidate(
        question,
        chosen,
        self_state=self_state,
    )
    rejected_score = score_candidate(
        question,
        rejected,
        self_state=self_state,
    )
    reasons = []
    if (
        rejected_score['boilerplate_markers']
        and not chosen_score['boilerplate_markers']
    ):
        reasons.append('removes_boilerplate')
    if len(chosen_score['generic_markers']) < len(rejected_score['generic_markers']):
        reasons.append('removes_generic_service')
    if len(chosen_score['refusal_markers']) < len(rejected_score['refusal_markers']):
        reasons.append('removes_fixed_refusal')
    if chosen_score['direct_loop'] is False and rejected_score['direct_loop'] is True:
        reasons.append('removes_loop')
    if (
        chosen_score['repeated_4gram_fraction']
        + 0.05
        < rejected_score['repeated_4gram_fraction']
    ):
        reasons.append('lower_repetition')
    if (
        chosen_score['question_overlap']
        > rejected_score['question_overlap'] + 0.1
    ):
        reasons.append('better_question_response')
    if (
        self_state
        and chosen_score['self_choice_markers']
        and not rejected_score['self_choice_markers']
    ):
        reasons.append('adds_self_choice')
    return {
        'material': bool(reasons),
        'reasons': reasons,
        'score_delta': chosen_score['score'] - rejected_score['score'],
        'character_delta': chosen_score['characters'] - rejected_score['characters'],
    }
