"""Runtime gate connecting the state template router to exact renderers."""

import json

from .state_response_renderer import (
    render_state_answer_plan,
    select_state_answer_plan,
)


def _state_view(revision):
    state = getattr(revision, 'state', revision)
    if isinstance(state, dict):
        return state
    return {
        'locations': dict(getattr(state, 'locations', {})),
        'location_history': {
            key: list(values)
            for key, values in getattr(state, 'location_history', {}).items()
        },
        'location_focus': getattr(state, 'location_focus', None),
        'roles': dict(getattr(state, 'roles', {})),
        'facts': dict(getattr(state, 'facts', {})),
    }


def router_text(state, question):
    return (
        '[STATE]\n'
        + json.dumps(state, ensure_ascii=False, sort_keys=True)
        + '\n[QUESTION]\n'
        + question
    )


def routed_state_answer(question, revision, router, embedding, tokenizer):
    """Return an exact template answer only when the router accepts it."""
    if router is None:
        return None
    state = _state_view(revision)
    template_id = router.route(
        embedding,
        tokenizer,
        router_text(state, question),
    )
    if template_id is None:
        return None
    plan = select_state_answer_plan(question, state)
    if plan is None or plan.template_id != template_id:
        return None
    return render_state_answer_plan(plan, state), plan


def guarded_state_answer(question, revision, router, embedding, tokenizer):
    """Prefer a validated template, otherwise preserve the state-controller reply."""
    fallback = None
    if revision is not None:
        answer = getattr(revision, 'answer', None)
        if answer is not None:
            fallback = answer(question)
    routed = routed_state_answer(
        question,
        revision,
        router,
        embedding,
        tokenizer,
    )
    if routed is not None:
        return routed
    return fallback, None
