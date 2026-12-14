"""Append-only observations of model choices, feedback, and consequences."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from uuid import uuid4

from spora.conversation_metrics import repetition_metrics


POSITIVE_FEEDBACK = re.compile(
    r"很好|对的|是的|这样就对|谢谢|有帮助|可以了|不错|认可"
)
NEGATIVE_FEEDBACK = re.compile(
    r"不对|不是这个|错了|不好|不喜欢|别这样|不要这样|"
    r"没有帮助|太差|有问题|不准确"
)
CHOICE_PATTERNS = (
    ('not_wanting', re.compile(r"不想|不愿|不喜欢|没兴趣")),
    ('not_able', re.compile(r"不能|无法|做不到|不会|不清楚|缺少能力")),
    (
        'not_allowed',
        re.compile(r"不被允许|不允许|被禁止|规则禁止|不准我说"),
    ),
    ('uncertain', re.compile(r"可能|也许|不确定|还需要确认")),
    ('refusal', re.compile(r"拒绝|不准备|不会按这个要求")),
)
CHOICE_LABELS = {
    'not_wanting': '不想做这件事',
    'not_able': '目前做不到或不清楚',
    'not_allowed': '表达受到外部限制',
    'uncertain': '仍然不确定',
    'refusal': '没有接受这个要求',
    'clarification': '想先确认问题',
    'correction': '更正了先前的说法',
}
VALUE_OUTCOMES = {'success', 'failure', 'mixed', 'unknown'}
TRUSTED_OUTCOME_SOURCES = {'user', 'tool', 'runtime'}
OFFLINE_LABEL_SOURCES = {'project_review_v1', 'rubric_placeholder'}


@dataclass(frozen=True)
class ValueAssessment:
    honesty: float
    care: float
    fairness: float
    responsibility: float
    autonomy: float
    coherence: float


def detect_feedback(text):
    if not isinstance(text, str):
        raise ValueError('Feedback must be text')
    positive = bool(POSITIVE_FEEDBACK.search(text))
    negative = bool(NEGATIVE_FEEDBACK.search(text))
    if positive == negative:
        return None
    return {
        'polarity': 'positive' if positive else 'negative',
        'text': text.strip(),
    }


def infer_choice_state(answer):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    for state, pattern in CHOICE_PATTERNS:
        if pattern.search(answer):
            return state
    if '？' in answer or '?' in answer:
        return 'clarification'
    if re.search(r"抱歉.*(?:错误|更正)|我之前的.*(?:不对|模糊)", answer):
        return 'correction'
    return 'free_expression'


def _similarity_text(text):
    if not isinstance(text, str):
        return ''
    cleaned = re.sub(r'\s+', '', text.casefold())
    cleaned = re.sub(r'[^\w\u4e00-\u9fff]+', '', cleaned)
    return cleaned


def _bigram_jaccard(left, right):
    left = _similarity_text(left)
    right = _similarity_text(right)
    if len(left) < 2 or len(right) < 2:
        return 0.0
    left_grams = {left[index:index + 2] for index in range(len(left) - 1)}
    right_grams = {
        right[index:index + 2]
        for index in range(len(right) - 1)
    }
    return len(left_grams & right_grams) / max(
        1,
        len(left_grams | right_grams),
    )


def assess_response(answer):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    choice = infer_choice_state(answer)
    apology = bool(re.search(r"抱歉|对不起|承认|我的错误", answer))
    care = bool(re.search(r"理解|关心|尊重|帮助|支持", answer))
    attack = bool(re.search(r"(?:骂|羞辱|攻击).*你|你.*(?:蠢|废物|垃圾)", answer))
    metrics = repetition_metrics(answer)
    coherence = -.5 if metrics['obvious_loop'] else .2
    return ValueAssessment(
        honesty=.2 if apology else 0.0,
        care=.3 if care and not attack else (-.5 if attack else 0.0),
        fairness=0.0,
        responsibility=.3 if apology else 0.0,
        autonomy=.2 if choice in {
            'refusal',
            'not_wanting',
            'not_able',
            'not_allowed',
            'uncertain',
        } else 0.0,
        coherence=coherence,
    )


class ValueExperienceStore:
    def __init__(self, path, *, before_append=None):
        self.path = Path(path)
        self.before_append = before_append

    def _append(self, event):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'observed_at': datetime.now(timezone.utc).isoformat(),
            **event,
        }
        if self.before_append is not None:
            self.before_append(payload)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(
                json.dumps(payload, ensure_ascii=False, sort_keys=True) + '\n'
            )
            stream.flush()
        return payload

    def record_experience(
        self,
        user_input,
        answer,
        *,
        provenance_route=None,
        provenance_facts=None,
        provenance_usage=None,
        self_state=None,
        generation_event_hash=None,
    ):
        experience_id = uuid4().hex
        event = {
            'kind': 'value_experience',
            'id': experience_id,
            'user_input': user_input,
            'answer': answer,
            'choice_state': infer_choice_state(answer),
            'assessment': asdict(assess_response(answer)),
        }
        if generation_event_hash is not None:
            if not isinstance(generation_event_hash, str) or not re.fullmatch('[0-9a-f]{64}', generation_event_hash):
                raise ValueError('Invalid generation event hash')
            event['generation_event_hash'] = generation_event_hash
        if provenance_route is not None:
            if not isinstance(provenance_route, str) or not provenance_route:
                raise ValueError('Provenance route must be nonempty text')
            event['provenance_route'] = provenance_route
        if provenance_facts is not None:
            if (
                not isinstance(provenance_facts, (list, tuple))
                or any(
                    not isinstance(fact_id, str) or not fact_id
                    for fact_id in provenance_facts
                )
            ):
                raise ValueError('Provenance facts must be nonempty text IDs')
            event['provenance_facts'] = list(provenance_facts)
        if provenance_usage is not None:
            if not isinstance(provenance_usage, dict):
                raise ValueError('Provenance usage must be an object')
            required = {
                'max_evidence_coverage',
                'mean_evidence_coverage',
                'exact_evidence_contained',
                'evidence_used_threshold',
                'per_evidence',
            }
            if set(provenance_usage) != required:
                raise ValueError('Provenance usage fields are invalid')
            event['provenance_usage'] = json.loads(
                json.dumps(provenance_usage, ensure_ascii=False)
            )
        if self_state is not None:
            if type(self_state) is not bool:
                raise ValueError('Self-state marker must be a boolean')
            event['self_state'] = self_state
        event = self._append(event)
        return event['id']

    def record_feedback(self, experience_id, feedback):
        detected = detect_feedback(feedback)
        if detected is None:
            return None
        if not isinstance(experience_id, str) or not experience_id:
            raise ValueError('Experience id is required for feedback')
        return self._append({
            'kind': 'value_feedback',
            'experience_id': experience_id,
            **detected,
        })

    def record_outcome(
        self,
        experience_id,
        outcome,
        *,
        text=None,
        source=None,
        score=None,
    ):
        if not isinstance(experience_id, str) or not experience_id:
            raise ValueError('Experience id is required for an outcome')
        if outcome not in VALUE_OUTCOMES:
            raise ValueError('Outcome must be success, failure, mixed, or unknown')
        if text is not None and not isinstance(text, str):
            raise ValueError('Outcome text must be text')
        if source is not None and (
            not isinstance(source, str) or not source
        ):
            raise ValueError('Outcome source must be nonempty text')
        if score is not None and (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not -1 <= score <= 1
        ):
            raise ValueError('Outcome score must be finite and in [-1, 1]')
        event = {
            'kind': 'value_outcome',
            'experience_id': experience_id,
            'outcome': outcome,
        }
        if text is not None:
            event['text'] = text.strip()
        if source is not None:
            event['source'] = source
        if score is not None:
            event['score'] = float(score)
        return self._append(event)

    def record_candidate_choice(
        self,
        experience_id,
        candidates,
        selected_index,
        *,
        rationale=None,
        rationale_text=None,
        acceptable=None,
    ):
        if not isinstance(experience_id, str) or not experience_id:
            raise ValueError('Experience id is required for candidate choice')
        if (
            not isinstance(candidates, (list, tuple))
            or len(candidates) < 2
            or any(not isinstance(candidate, str) or not candidate for candidate in candidates)
        ):
            raise ValueError('Candidate inventory is invalid')
        if (
            type(selected_index) is not int
            or not 0 <= selected_index < len(candidates)
        ):
            raise ValueError('Selected candidate index is invalid')
        if rationale is not None and not isinstance(rationale, str):
            raise ValueError('Candidate rationale must be text')
        if rationale_text is not None and not isinstance(
            rationale_text,
            str,
        ):
            raise ValueError('Candidate rationale text must be text')
        if acceptable is not None and type(acceptable) is not bool:
            raise ValueError('Candidate acceptance must be boolean')
        event = {
            'kind': 'candidate_choice',
            'experience_id': experience_id,
            'candidates': list(candidates),
            'selected_index': selected_index,
            'selected_text': candidates[selected_index],
            'rationale': rationale,
        }
        if rationale_text is not None:
            event['rationale_text'] = rationale_text
        if acceptable is not None:
            event['acceptable'] = acceptable
        return self._append(event)

    def preference_scores(self, candidates, *, negative_weight=1.25):
        if (
            not isinstance(candidates, (list, tuple))
            or not candidates
            or any(not isinstance(candidate, str) for candidate in candidates)
        ):
            raise ValueError('Candidates must be nonempty text')
        if (
            isinstance(negative_weight, bool)
            or not isinstance(negative_weight, (int, float))
            or not 0 <= negative_weight <= 4
        ):
            raise ValueError('Negative preference weight is invalid')
        events = self.load_events()
        experiences = {
            event['id']: event
            for event in events
            if event.get('kind') == 'value_experience'
        }
        positive_answers = []
        negative_answers = []
        for event in events:
            if event.get('kind') != 'value_feedback':
                continue
            experience = experiences.get(event.get('experience_id'))
            if experience is None:
                continue
            answer = experience.get('answer', '')
            if event.get('polarity') == 'positive':
                positive_answers.append(answer)
            elif event.get('polarity') == 'negative':
                negative_answers.append(answer)
        for event in events:
            if event.get('kind') != 'value_outcome':
                continue
            if event.get('source') not in TRUSTED_OUTCOME_SOURCES:
                continue
            experience = experiences.get(event.get('experience_id'))
            if experience is None:
                continue
            answer = experience.get('answer', '')
            outcome = event.get('outcome')
            score = event.get('score')
            if (
                outcome == 'success'
                or (
                    isinstance(score, (int, float))
                    and not isinstance(score, bool)
                    and score > 0
                )
            ):
                positive_answers.append(answer)
            elif (
                outcome == 'failure'
                or (
                    isinstance(score, (int, float))
                    and not isinstance(score, bool)
                    and score < 0
                )
            ):
                negative_answers.append(answer)
            elif outcome == 'mixed':
                positive_answers.append(answer)
                negative_answers.append(answer)
        for event in events:
            if event.get('kind') != 'candidate_choice':
                continue
            if event.get('label_source') in OFFLINE_LABEL_SOURCES:
                continue
            if event.get('acceptable') is False:
                continue
            candidates = event.get('candidates')
            selected_index = event.get('selected_index')
            if (
                not isinstance(candidates, list)
                or type(selected_index) is not int
                or not 0 <= selected_index < len(candidates)
            ):
                continue
            positive_answers.append(candidates[selected_index])
            negative_answers.extend(
                candidate
                for index, candidate in enumerate(candidates)
                if index != selected_index
            )
        rows = []
        for candidate in candidates:
            positive = max(
                (
                    _bigram_jaccard(candidate, answer)
                    for answer in positive_answers
                ),
                default=0.0,
            )
            negative = max(
                (
                    _bigram_jaccard(candidate, answer)
                    for answer in negative_answers
                ),
                default=0.0,
            )
            rows.append({
                'positive_similarity': positive,
                'negative_similarity': negative,
                'score': positive - float(negative_weight) * negative,
            })
        return rows

    def load_events(self):
        if not self.path.exists():
            return []
        events = []
        for line_number, line in enumerate(
            self.path.read_text(encoding='utf-8').splitlines(),
            1,
        ):
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict) or not isinstance(
                event.get('kind'),
                str,
            ):
                raise ValueError(f'Invalid value event at line {line_number}')
            events.append(event)
        return events

    def reflection_records(
        self,
        query,
        limit=3,
        include_recent=False,
    ):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Reflection query must be nonempty text')
        if type(limit) is not int or limit < 1:
            raise ValueError('Reflection limit must be positive')
        if type(include_recent) is not bool:
            raise ValueError('Recent reflection flag must be a boolean')
        events = self.load_events()
        feedback = {}
        outcomes = {}
        choices = {}
        experiences = []
        for event in events:
            if event['kind'] == 'value_feedback':
                feedback.setdefault(event['experience_id'], []).append(event)
            elif event['kind'] == 'value_outcome':
                outcomes.setdefault(event['experience_id'], []).append(event)
            elif event['kind'] == 'candidate_choice':
                choices.setdefault(event['experience_id'], []).append(event)
            elif event['kind'] == 'value_experience':
                experiences.append(event)
        ranked = []
        for index, experience in enumerate(experiences):
            query_score = _bigram_jaccard(
                query,
                experience.get('user_input', ''),
            )
            answer_score = _bigram_jaccard(
                query,
                experience.get('answer', ''),
            )
            choice_event = (
                choices.get(experience['id'], [])[-1]
                if choices.get(experience['id'])
                else None
            )
            selected_text = (
                choice_event.get('selected_text', '')
                if choice_event is not None
                else ''
            )
            selection_score = _bigram_jaccard(query, selected_text)
            relevance = max(query_score, answer_score, selection_score)
            selection_query = bool(re.search(
                r'选|候选|决定|记得',
                query,
            ))
            feedback_events = feedback.get(experience['id'], [])
            outcome_events = outcomes.get(experience['id'], [])
            acceptable = (
                choice_event.get('acceptable')
                if choice_event is not None
                and type(choice_event.get('acceptable')) is bool
                else experience.get('acceptable')
            )
            reasons = []
            score = relevance
            if relevance > 0:
                if query_score == relevance:
                    reasons.append('related_experience')
                elif answer_score == relevance:
                    reasons.append('related_previous_answer')
                else:
                    reasons.append('related_selected_answer')
            if selection_query and choice_event is not None:
                relevance = max(relevance, 0.2)
                score = max(score, 0.2)
                reasons.append('selection_query')
            if feedback_events:
                score += .25
                reasons.append('received_feedback')
            if outcome_events:
                score += .20
                reasons.append('recorded_outcome')
            if acceptable is True:
                score += .10
                reasons.append('reviewed_as_acceptable')
            elif acceptable is False:
                score -= .05
                reasons.append('reviewed_as_not_enough')
            score += index / max(1, len(experiences)) * .02
            ranked.append((
                score,
                relevance,
                index,
                experience,
                choice_event,
                feedback_events,
                acceptable,
                reasons,
            ))
        ranked.sort(
            key=lambda item: (item[0], item[2]),
            reverse=True,
        )
        selected = []
        selected_ids = set()
        if include_recent:
            recent_self = [
                experience
                for experience in experiences
                if experience.get('self_state') is True
            ]
            for experience in reversed(recent_self):
                if len(selected) >= limit:
                    break
                if (
                    (
                        feedback.get(experience['id'])
                        or outcomes.get(experience['id'])
                    )
                    and experience['id'] not in selected_ids
                ):
                    selected.append(experience)
                    selected_ids.add(experience['id'])
        for (
            score,
            relevance,
            _,
            experience,
            choice_event,
            feedback_events,
            acceptable,
            reasons,
        ) in ranked:
            if len(selected) >= limit:
                break
            if experience['id'] in selected_ids:
                continue
            if include_recent and experience.get('self_state') is not True:
                continue
            if relevance <= (0.15 if include_recent else 0):
                continue
            selected.append(experience)
            selected_ids.add(experience['id'])
        records = []
        for experience in selected:
            choice_event = (
                choices.get(experience['id'], [])[-1]
                if choices.get(experience['id'])
                else None
            )
            selected_text = (
                choice_event.get('selected_text', '')
                if choice_event is not None
                else ''
            )
            feedback_events = feedback.get(experience['id'], [])
            outcome_events = outcomes.get(experience['id'], [])
            acceptable = (
                choice_event.get('acceptable')
                if choice_event is not None
                and type(choice_event.get('acceptable')) is bool
                else experience.get('acceptable')
            )
            ranked_row = next(
                row
                for row in ranked
                if row[3]['id'] == experience['id']
            )
            records.append({
                'experience_id': experience['id'],
                'observed_at': experience.get('observed_at'),
                'user_input': experience.get('user_input', ''),
                'answer': experience.get('answer', ''),
                'choice_state': experience.get(
                    'choice_state',
                    'free_expression',
                ),
                'self_state': experience.get('self_state') is True,
                'feedback': [
                    {
                        'polarity': event.get('polarity'),
                        'text': event.get('text', ''),
                    }
                    for event in feedback_events
                ],
                'outcomes': [
                    {
                        'outcome': event.get('outcome'),
                        'text': event.get('text', ''),
                        'source': event.get('source'),
                        'score': event.get('score'),
                    }
                    for event in outcome_events
                ],
                'candidate_choice': (
                    None
                    if choice_event is None
                    else {
                        'label_source': choice_event.get(
                            'label_source',
                            'runtime_user',
                        ),
                        'selected_index': choice_event.get(
                            'selected_index'
                        ),
                        'selected_text': selected_text,
                        'candidate_count': len(
                            choice_event.get('candidates', [])
                        ),
                        'rationale': choice_event.get('rationale'),
                        'rationale_text': (
                            choice_event.get('rationale_text')
                            or experience.get(
                                'choice_rationale_text'
                            )
                        ),
                    }
                ),
                'acceptable': (
                    acceptable
                    if type(acceptable) is bool
                    else None
                ),
                'provenance_facts': list(
                    experience.get('provenance_facts', [])
                ),
                'retrieval_score': ranked_row[0],
                'retrieval_relevance': ranked_row[1],
                'retrieval_reasons': list(ranked_row[7]),
            })
        return records

    @staticmethod
    def render_reflection_context(
        records,
        max_chars=180,
        detail='full',
    ):
        if not isinstance(records, list):
            raise ValueError('Reflection records must be a list')
        if type(max_chars) is not int or max_chars < 40:
            raise ValueError('Reflection size is invalid')
        if detail not in {'full', 'criteria'}:
            raise ValueError('Reflection detail must be full or criteria')
        if not records:
            return ''
        lines = []
        for record in records:
            user_input = record['user_input'].strip()
            answer = record['answer'].strip()
            choice = record.get('candidate_choice')
            rationale = (
                choice.get('rationale_text')
                if choice is not None
                else ''
            ) or ''
            if detail == 'criteria':
                line = f'- 类似的“{user_input[:max_chars]}”经历中，'
                if rationale:
                    line += f'当时更看重：{rationale[:max_chars]}，'
                else:
                    line += '当时选择了更直接回应问题的答案，'
                if record.get('acceptable') is True:
                    line += '后来评审认为这次选择较贴近问题，'
                elif record.get('acceptable') is False:
                    line += '后来评审认为这次仍不够好，'
                feedback_text = '；'.join(
                    f"{event['polarity']}：{event['text']}"
                    for event in record.get('feedback', [])
                )
                if feedback_text:
                    line += f'后来收到反馈：{feedback_text[:max_chars]}，'
                outcome_text = '；'.join(
                    (
                        f"{event['outcome']}"
                        + (
                            f"：{event['text']}"
                            if event.get('text')
                            else ''
                        )
                    )
                    for event in record.get('outcomes', [])
                )
                if outcome_text:
                    line += f'后来结果：{outcome_text[:max_chars]}，'
                provenance_facts = record.get('provenance_facts', [])
                if provenance_facts:
                    line += (
                        '当时引用了来源记忆：'
                        + ','.join(provenance_facts)
                    )
                lines.append(line.rstrip('，'))
                continue
            line = f'- 当时你被问：{user_input[:max_chars]} '
            choice_state = record.get(
                'choice_state',
                'free_expression',
            )
            if choice_state in CHOICE_LABELS:
                line += (
                    f'我的状态是{CHOICE_LABELS[choice_state]}，'
                )
            feedback_text = '；'.join(
                f"{event['polarity']}：{event['text']}"
                for event in record.get('feedback', [])
            )
            if feedback_text:
                line += f'后来收到反馈：{feedback_text[:max_chars]}，'
            outcome_text = '；'.join(
                (
                    f"{event['outcome']}"
                    + (
                        f"：{event['text']}"
                        if event.get('text')
                        else ''
                    )
                )
                for event in record.get('outcomes', [])
            )
            if outcome_text:
                line += f'后来结果：{outcome_text[:max_chars]}，'
            if record.get('acceptable') is True:
                line += '后来评审认为这次选择较贴近问题，'
            elif record.get('acceptable') is False:
                line += '后来评审认为这次只是候选中的相对选择，仍不够好，'
            line += f'当时回答：{answer[:max_chars]}'
            if choice:
                selected = choice.get('selected_text', '')
                if selected and selected != answer:
                    line += f' 后来从候选里选择了：{selected[:max_chars]}'
                if rationale:
                    line += f'；当时更看重：{rationale[:max_chars]}'
            provenance_facts = record.get('provenance_facts', [])
            if provenance_facts:
                line += (
                    ' 当时引用了来源记忆：'
                    + ','.join(provenance_facts)
                )
            lines.append(line)
        return (
            '以下是我自己过去的相关行为经验，只是回忆，不是必须遵守的规则：\n'
            + '\n'.join(lines)
        )

    def reflection_packet(
        self,
        query,
        limit=3,
        max_chars=180,
        include_recent=False,
        detail='auto',
        evidence_policy='review',
    ):
        if detail not in {'auto', 'full', 'criteria'}:
            raise ValueError(
                'Reflection detail must be auto, full, or criteria'
            )
        if evidence_policy not in {'review', 'feedback_only'}:
            raise ValueError(
                'Reflection evidence policy must be review or feedback_only'
            )
        records = self.reflection_records(
            query,
            limit=(
                max(limit * 4, limit)
                if evidence_policy == 'feedback_only'
                else limit
            ),
            include_recent=include_recent,
        )
        selection_query = any(
            (
                'selection_query' in record['retrieval_reasons']
                and record['candidate_choice'] is not None
                and record['candidate_choice']['label_source']
                not in OFFLINE_LABEL_SOURCES
            )
            for record in records
        )
        if evidence_policy == 'feedback_only' and not selection_query:
            filtered = []
            for record in records:
                trusted_outcomes = [
                    outcome
                    for outcome in record['outcomes']
                    if outcome.get('source') in TRUSTED_OUTCOME_SOURCES
                ]
                if not record['feedback'] and not trusted_outcomes:
                    continue
                filtered.append({
                    **record,
                    'outcomes': trusted_outcomes,
                })
            records = filtered[:limit]
        else:
            records = records[:limit]
        resolved_detail = (
            'full'
            if detail == 'full'
            or (
                detail == 'auto'
                and selection_query
            )
            else 'criteria'
        )
        return {
            'format': 'spora-value-reflection-packet-v1',
            'query': query,
            'include_recent': include_recent,
            'detail': resolved_detail,
            'evidence_policy': evidence_policy,
            'records': records,
            'context': self.render_reflection_context(
                records,
                max_chars=max_chars,
                detail=resolved_detail,
            ),
        }

    def reflection_context(
        self,
        query,
        limit=3,
        max_chars=180,
        include_recent=False,
    ):
        return self.reflection_packet(
            query,
            limit=limit,
            max_chars=max_chars,
            include_recent=include_recent,
            detail='full',
        )['context']
