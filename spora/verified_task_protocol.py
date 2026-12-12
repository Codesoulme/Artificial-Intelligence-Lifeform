"""Structured results for deterministic tasks delegated to verified tools."""

from dataclasses import dataclass
import json

from .research_reasoning_controls import reasoning_control_result


FORMAT = 'spora-verified-task-v1'

TASK_KINDS = {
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

    def as_dict(self):
        return {
            'format': FORMAT,
            'task': self.task,
            'status': self.status,
            'answer': self.answer,
            'verifier': self.verifier,
            'confidence': self.confidence,
            'evidence': list(self.evidence),
        }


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
    return VerifiedTaskResult(
        task=task,
        status=status,
        answer=result['answer'],
        verifier=f'rule:{control}',
        confidence=1.,
        evidence=(f'input:{question}',),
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
