import unittest

import torch

from spora.research_revision_span_scorer import (
    Candidate, candidate_matrix, complete_lexical_triggers, complete_role_segments,
    complete_transfer_segments,
)


class RevisionSpanCompletionTests(unittest.TestCase):
    def test_role_segments_fill_missing_pair(self):
        text = "换成何青关灯、罗遥开门。"
        selected = [('trigger', Candidate(0, 2)), ('person', Candidate(7, 2)),
                    ('task', Candidate(9, 2))]
        selected = complete_lexical_triggers(text, selected)
        selected = complete_role_segments(text, selected)
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('person', '何青'), values)
        self.assertIn(('task', '关灯'), values)

    def test_transfer_segments_fill_recipient_and_item(self):
        text = "米乐把雨伞借给闻舟；雨伞已经还给米乐。"
        selected = [('person', Candidate(0, 2)), ('item', Candidate(3, 2)),
                    ('trigger', Candidate(5, 2)), ('person', Candidate(7, 2)),
                    ('person', Candidate(16, 2))]
        selected = complete_lexical_triggers(text, selected)
        selected = complete_transfer_segments(text, selected)
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('trigger', '还给'), values)
        self.assertIn(('item', '雨伞'), values)
        self.assertIn(('person', '米乐'), values)

    def test_transfer_segments_repair_cross_clause_person_guess(self):
        text = "沈砚把录音笔借给沈安，白露把钥匙串借给白禾。"
        selected = complete_transfer_segments(
            text, complete_lexical_triggers(text, []),
        )
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('person', '沈砚'), values)
        self.assertIn(('person', '沈安'), values)
        self.assertIn(('person', '白露'), values)
        self.assertIn(('person', '白禾'), values)
        self.assertNotIn(('person', '沈安，白露'), values)

    def test_return_segments_strip_pronoun_and_ba(self):
        text = "她把雨伞还给米乐。"
        selected = complete_transfer_segments(
            text, complete_lexical_triggers(text, []),
        )
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('item', '雨伞'), values)
        self.assertIn(('person', '米乐'), values)
        self.assertNotIn(('item', '她把雨伞'), values)

    def test_candidates_do_not_cross_clause_punctuation(self):
        text = "沈安，白露"
        features, candidates = candidate_matrix(torch.zeros(len(text), 4), text)
        self.assertEqual(len(features), len(candidates))
        for candidate in candidates:
            self.assertNotIn('，', text[candidate.start:candidate.start + candidate.length])

    def test_closed_trigger_overrides_overlapping_misclassification(self):
        text = "换成闻岚调试音响。"
        selected = [('person', Candidate(1, 2))]
        selected = complete_lexical_triggers(text, selected)
        selected = complete_role_segments(text, selected)
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('trigger', '换成'), values)
        self.assertIn(('person', '闻岚'), values)
        self.assertIn(('task', '调试音响'), values)

    def test_huancheng_keeps_person_before_full_task(self):
        text = "顾安换成检查设备。"
        selected = complete_role_segments(text, complete_lexical_triggers(text, []))
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('person', '顾安'), values)
        self.assertIn(('task', '检查设备'), values)
        self.assertNotIn(('person', '检查'), values)

    def test_pronoun_does_not_synthesize_a_person_span(self):
        text = "她换成发资料。"
        selected = complete_role_segments(text, complete_lexical_triggers(text, []))
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('trigger', '换成'), values)
        self.assertIn(('task', '发资料'), values)
        self.assertFalse(any(kind == 'person' for kind, _ in values))

    def test_add_and_remove_multiple_duties(self):
        text = "闻岚还负责调试音响。"
        selected = complete_role_segments(text, complete_lexical_triggers(text, []))
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('person', '闻岚'), values)
        self.assertIn(('task', '调试音响'), values)

        text = "闻岚不再负责调试音响。"
        selected = complete_role_segments(text, complete_lexical_triggers(text, []))
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('trigger', '不再负责'), values)
        self.assertIn(('task', '调试音响'), values)

    def test_role_task_expands_to_full_clause(self):
        text = "许宁负责保管钥匙。"
        selected = complete_role_segments(text, complete_lexical_triggers(text, []))
        values = {(kind, text[item.start:item.start + item.length]) for kind, item in selected}
        self.assertIn(('person', '许宁'), values)
        self.assertIn(('task', '保管钥匙'), values)


if __name__ == '__main__':
    unittest.main()
