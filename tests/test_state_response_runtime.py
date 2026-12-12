import unittest

from spora.research_revision_state import RevisionState
from spora.state_response_runtime import guarded_state_answer, routed_state_answer


class FakeRouter:
    def __init__(self, template_id):
        self.template_id = template_id

    def route(self, _embedding, _tokenizer, _text):
        return self.template_id


class FakeRevision:
    def __init__(self, state, fallback):
        self.state = state
        self.fallback = fallback
        self.calls = 0

    def answer(self, _question):
        self.calls += 1
        return self.fallback


class StateResponseRuntimeTests(unittest.TestCase):
    def test_router_acceptance_produces_exact_value(self):
        state = RevisionState(facts={'purchase': '2斤白水壶'})
        answer, plan = routed_state_answer(
            '最终买什么和数量？',
            state,
            FakeRouter('purchase_final'),
            object(),
            object(),
        )
        self.assertEqual(answer, '2斤白水壶。')
        self.assertEqual(plan.template_id, 'purchase_final')

    def test_abstain_or_router_plan_mismatch_falls_back(self):
        state = RevisionState(
            locations={'蓝伞': '车里'},
            location_history={'蓝伞': ['门边', '车里']},
            location_focus='蓝伞',
        )
        self.assertIsNone(routed_state_answer(
            '蓝伞现在在哪里？',
            state,
            FakeRouter(None),
            object(),
            object(),
        ))
        self.assertIsNone(routed_state_answer(
            '蓝伞现在在哪里？',
            state,
            FakeRouter('purchase_final'),
            object(),
            object(),
        ))

    def test_guarded_answer_prefers_exact_template_and_preserves_fallback_side_effect(self):
        revision = FakeRevision(
            RevisionState(facts={'purchase': '2斤白水壶'}),
            '旧回答',
        )
        answer, plan = guarded_state_answer(
            '最终买什么和数量？',
            revision,
            FakeRouter('purchase_final'),
            object(),
            object(),
        )
        self.assertEqual(answer, '2斤白水壶。')
        self.assertEqual(plan.template_id, 'purchase_final')
        self.assertEqual(revision.calls, 1)

    def test_guarded_answer_falls_back_when_router_abstains(self):
        revision = FakeRevision(RevisionState(
            locations={'蓝伞': '车里'},
            location_history={'蓝伞': ['门边', '车里']},
        ), '旧回答')
        answer, plan = guarded_state_answer(
            '蓝伞现在在哪里？',
            revision,
            FakeRouter(None),
            object(),
            object(),
        )
        self.assertEqual(answer, '旧回答')
        self.assertIsNone(plan)
        self.assertEqual(revision.calls, 1)

    def test_guarded_answer_falls_back_when_router_misses_state_binding(self):
        revision = FakeRevision(
            RevisionState(facts={'purchase': '2斤白水壶'}),
            '旧回答',
        )
        answer, plan = guarded_state_answer(
            '蓝伞现在在哪里？',
            revision,
            FakeRouter('purchase_final'),
            object(),
            object(),
        )
        self.assertEqual(answer, '旧回答')
        self.assertIsNone(plan)
        self.assertEqual(revision.calls, 1)


if __name__ == '__main__':
    unittest.main()
