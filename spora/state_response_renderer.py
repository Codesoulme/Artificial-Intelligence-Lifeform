"""Validated templates for exact rendering of structured state values."""

from dataclasses import dataclass
import re


FORMAT = 'spora-state-response-plan-v1'
TEMPLATE_IDS = (
    'location_current',
    'location_origin',
    'role_summary',
    'purchase_final',
)
PLACEHOLDER = re.compile(r'\{([a-z_]+)\}')


@dataclass(frozen=True)
class StateAnswerPlan:
    template_id: str
    variables: dict

    def as_dict(self):
        return {
            'format': FORMAT,
            'template_id': self.template_id,
            'variables': dict(self.variables),
        }


def _location_item(question, state):
    for item in state.get('locations', {}):
        if item in question:
            return item
    if re.search(r'如果.*?没有.*?(?:回|去)哪里找', question):
        return state.get('location_focus')
    return None


def select_state_answer_plan(question, state):
    """Select a constrained response template without copying state values."""
    if not isinstance(question, str) or not isinstance(state, dict):
        return None
    locations = state.get('locations') or {}
    histories = state.get('location_history') or {}
    location_item = _location_item(question, state)
    if location_item in locations and '在哪' in question:
        return StateAnswerPlan(
            'location_current',
            {
                'item': location_item,
                'place': locations[location_item],
            },
        )
    if (
        location_item in histories
        and histories[location_item]
        and re.search(r'如果.*?没有.*?(?:回|去)哪里找', question)
    ):
        return StateAnswerPlan(
            'location_origin',
            {
                'item': location_item,
                'place': histories[location_item][0],
            },
        )
    roles = state.get('roles') or {}
    if roles and re.search(r'谁负责|负责什么|角色分工|分工', question):
        return StateAnswerPlan(
            'role_summary',
            {
                'rows': [
                    f'{name}{task}'
                    for task, name in sorted(roles.items())
                ],
            },
        )
    purchase = (state.get('facts') or {}).get('purchase')
    if purchase and re.search(r'(?:最终|最后).{0,8}(?:买|购)', question):
        return StateAnswerPlan(
            'purchase_final',
            {'value': purchase},
        )
    return None


def render_state_answer_plan(plan, state):
    """Render exact state values after validating the template and bindings."""
    if not isinstance(plan, StateAnswerPlan):
        raise ValueError('A StateAnswerPlan is required')
    if plan.template_id not in TEMPLATE_IDS:
        raise ValueError('Unknown state response template')
    if not isinstance(state, dict):
        raise ValueError('Structured state is required')
    variables = plan.variables
    if plan.template_id in {'location_current', 'location_origin'}:
        item = variables.get('item')
        if item not in (state.get('locations') or {}):
            raise ValueError('Location item is not in state')
        place = variables.get('place')
        mapping = state.get('locations') or {}
        history = state.get('location_history') or {}
        expected_place = (
            history.get(item, [None])[0]
            if plan.template_id == 'location_origin'
            else mapping.get(item)
        )
        if place != expected_place:
            raise ValueError('Location template value differs from state')
        return (
            f'{item}现在在{place}。'
            if plan.template_id == 'location_current'
            else f'{item}最早在{place}。'
        )
    if plan.template_id == 'role_summary':
        rows = variables.get('rows')
        roles = state.get('roles') or {}
        expected = [f'{name}{task}' for task, name in sorted(roles.items())]
        if rows != expected:
            raise ValueError('Role template rows differ from state')
        return '，'.join(rows) + '。'
    value = variables.get('value')
    expected = (state.get('facts') or {}).get('purchase')
    if value != expected:
        raise ValueError('Purchase template value differs from state')
    return f'{value}。'


def answer_state_question(question, state):
    plan = select_state_answer_plan(question, state)
    if plan is None:
        return None
    return render_state_answer_plan(plan, state), plan
