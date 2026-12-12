"""Structured results for deterministic tasks delegated to verified tools."""

from dataclasses import dataclass
import json

from .generative_ui_protocol import presentation_for_verified_task
from .research_reasoning_controls import reasoning_control_result


FORMAT = 'spora-verified-task-v1'

TASK_KINDS = {
    'function_dot_notation': 'explanation',
    'circle_intersection_area': 'geometry',
    'ipv4_last_octet_zero': 'explanation',
    'r_vector_minimum': 'programming',
    'simple_arithmetic': 'arithmetic',
    'ordering_instruction': 'ordering',
    'simple_plan': 'planning',
    'topic_explanation': 'explanation',
    'weekday_shift': 'date_reasoning',
    'realtime_information_unknown': 'unknown',
    'unknown_record_boundary': 'unknown',
    'constrained_staple_food': 'recommendation',
    'ambiguous_reference': 'clarification',
    'budget_trip': 'planning',
    'transport_total_time': 'comparison',
    'altitude_boiling': 'explanation',
}


@dataclass(frozen=True)
class VerifiedTaskResult:
    task: str
    status: str
    answer: str
    verifier: str
    confidence: float
    evidence: tuple[str, ...] = ()
    presentation: dict | None = None

    def as_dict(self):
        result = {
            'format': FORMAT,
            'task': self.task,
            'status': self.status,
            'answer': self.answer,
            'verifier': self.verifier,
            'confidence': self.confidence,
            'evidence': list(self.evidence),
        }
        if self.presentation is not None:
            result['presentation'] = self.presentation
        return result


def execute_verified_task(question):
    result = reasoning_control_result(question)
    if result is None:
        return None
    control = result['control']
    task = TASK_KINDS[control]
    status = (
        'clarification'
        if task == 'clarification'
        else 'unknown'
        if task == 'unknown'
        else 'verified'
    )
    presentation = presentation_for_verified_task(task, status, result['answer'])
    return VerifiedTaskResult(
        task=task,
        status=status,
        answer=result['answer'],
        verifier=f'rule:{control}',
        confidence=1.,
        evidence=(f'input:{question}',),
        presentation=(
            presentation.as_dict()
            if presentation is not None
            else None
        ),
    )


def verified_task_context(question, result):
    if not isinstance(result, VerifiedTaskResult):
        raise ValueError('A VerifiedTaskResult is required')
    return json.dumps({
        'question': question,
        'verified_result': result.as_dict(),
        'render_instruction': (
            'Answer from verified_result.answer. Preserve exact values and do not '
            'change verified facts or computations.'
        ),
    }, ensure_ascii=False, sort_keys=True)
