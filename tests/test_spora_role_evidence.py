import unittest

import torch

from scripts.audit_spora_role_abstention import margins
from spora import research_role_compaction as compact
from spora import research_role_evidence as study


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(study.contrasts([
            ('{x}拿{a}，{y}拿{b}，{c}剩余。问{q}', '甲乙', ['红', '绿', '蓝'])]))
        self.labels = [y for _, y in self.rows]
        e = torch.eye(10)
        self.base = e[:, :3]
        self.anchors = e[:3]
        self.x = e[3:6]

    def test_constant_word_bag_and_balanced_targets(self):
        self.assertEqual(len(set(s for s, _ in self.rows)), 18)
        for i in range(0, 18, 6):
            rows = self.rows[i:i+6]
            self.assertEqual(len({tuple(sorted(s)) for s, _ in rows}), 1)
            self.assertEqual(sorted(y for _, y in rows), [0, 0, 1, 1, 2, 2])
            for text, label in rows:
                self.assertEqual(text[(2, 6, 8)[label]], text[-1])

    def test_invalid_template_or_unbalanced_group(self):
        with self.assertRaises(ValueError):
            list(study.contrasts([('{x}{y}{a}{b}{c}{q}', '甲乙', ['红', '绿', '蓝色'])]))
        with self.assertRaises(ValueError):
            study.paired([0]*6, [0]*6)

    def test_evidence_distinct_from_correct_person(self):
        y = self.labels
        swap = [1-v if v != 2 else v for v in y]
        self.assertEqual(study.paired(y, swap), dict(six=0, four=0, evidence=3, fixed=0))
        self.assertEqual(study.paired(y, [2]*18), dict(six=0, four=0, evidence=0, fixed=3))
        self.assertEqual(study.paired(y, y), dict(six=3, four=3, evidence=3, fixed=0))

    def test_tied_person_not_counted_as_correct_order(self):
        scores = torch.tensor([[2., 1., 3.], [1., 1., 2.], [4., 2., 6.], [1., 2., 0.]])
        self.assertEqual(margins(scores, [0, 1, 1, 2]),
                         dict(missed=3, ahead=1, ties=1, behind=1, all_known=3, ordered=1, invented=1))

    def test_unknown_has_no_person_vote(self):
        known = study.ProtectedRoles(self.base, self.anchors, self.x[:2], [1, 0])
        all_rows = study.ProtectedRoles(self.base, self.anchors, self.x, [1, 0, 2])
        unknown = study.ProtectedRoles(self.base, self.anchors, self.x[2:], [2])
        for a, b in zip((known, unknown), (all_rows, None)):
            expected = b.scores(self.x)[1][:, 1] if b else torch.zeros(3)
            torch.testing.assert_close(a.scores(self.x)[1][:, 1], expected)
        for p in all_rows.predict(self.x):
            self.assertEqual(p.tolist(), [1, 0, 2])

    def test_protection_and_complete_withdrawal(self):
        model = study.ProtectedRoles(self.base, self.anchors, self.x, [1, 0, 2])
        empty = study.ProtectedRoles(self.base, self.anchors, self.x[:0], [])
        for a, b in zip(model.scores(self.anchors), empty.scores(self.anchors)):
            torch.testing.assert_close(a, b)
        for pred in empty.predict(torch.eye(10)):
            self.assertEqual(pred.tolist(), self.base.argmax(1).tolist())
        with self.assertRaises(ValueError):
            study.ProtectedRoles(self.base, self.anchors, self.anchors, [0, 1, 2])

    def test_independent_fit_uses_no_unresolved_rows_for_identity(self):
        first = study.fit_split(self.x, [1, 0, 2])
        altered = self.x.clone()
        altered[2] += self.x[1]
        second = study.fit_split(altered, [1, 0, 2])
        torch.testing.assert_close(first[:, 1], second[:, 1])
        self.assertFalse(torch.equal(first[:, 0], second[:, 0]))

    def test_reproject_removes_leakage_without_dropping_actual_update(self):
        model = study.ProtectedRoles(self.base, self.anchors, self.x, [1, 0, 2])
        anchors = torch.cat((self.anchors, self.anchors[:1]))
        model.banks[0].keys[0, 0] += .01
        raw = compact.compile_delta(model, anchors, project=False)
        fixed = compact.compile_delta(model, anchors)
        self.assertGreater(float((anchors.double() @ raw).abs().max()), .001)
        self.assertEqual(float((anchors.double() @ fixed).abs().max()), 0.)
        torch.testing.assert_close(self.x.double() @ raw, self.x.double() @ fixed)
        for choices in compact.predictions(compact.scores(self.x, self.base, fixed)):
            self.assertEqual(choices.tolist(), [1, 0, 2])

    def test_compiled_empty_and_unknown_only(self):
        empty = study.ProtectedRoles(self.base, self.anchors, self.x[:0], [])
        unknown = study.ProtectedRoles(self.base, self.anchors, self.x[:1], [2])
        self.assertEqual(compact.compile_delta(empty, self.anchors).count_nonzero(), 0)
        delta = compact.compile_delta(unknown, self.anchors)
        self.assertEqual(delta[:, 4].count_nonzero(), 0)
        for choices in compact.predictions(compact.scores(self.x[:1], self.base, delta)):
            self.assertEqual(choices.tolist(), [2])
        with self.assertRaises(ValueError):
            compact.compile_delta(unknown, self.anchors[:0])
