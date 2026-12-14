import unittest

from spora.research_decision_events import DecisionEvent as Event, current_decision


class CurrentDecisionTests(unittest.TestCase):
    def test_new_choice_reanchors_unnamed_deferral(self):
        events = [(Event.PICK, '东店'), (Event.DEFER_FOCUS, None)]
        self.assertIsNone(current_decision(events, initial='北店', focus='西店'))

    def test_deferring_a_separate_offer_keeps_the_current_choice(self):
        self.assertEqual(current_decision([(Event.DEFER_FOCUS, None)],
                                          initial='东店', focus='西店'), '东店')
        self.assertEqual(current_decision([(Event.DEFER_NAMED, '西店')],
                                          initial='东店'), '东店')

    def test_explicit_choice_can_follow_a_deferral(self):
        events = [(Event.DEFER_FOCUS, None), (Event.PICK, '东店')]
        self.assertEqual(current_decision(events, initial='北店', focus='北店'), '东店')


if __name__ == '__main__':
    unittest.main()
