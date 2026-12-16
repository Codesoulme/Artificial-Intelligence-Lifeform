import unittest

from scripts import audit_spora_matched_venues as trial
from scripts import score_spora_matched_venues as score


class Characters:
    @staticmethod
    def decode(tokens):
        return ''.join(tokens)


class MatchedVenuesTests(unittest.TestCase):
    def test_only_one_evidence_owner_changes(self):
        rows = trial.rows()
        self.assertEqual(len({r['venue'] for r in rows}), 8)
        for edit in trial.TARGETS:
            changed = trial.rows(edit)
            self.assertEqual(score.edited(rows, changed), edit)
            a, b = [[list(r['question']) for r in batch] for batch in (rows, changed)]
            trial.validate(Characters(), a, b, edit)
            b[edit+1][0] = 'X'
            with self.assertRaisesRegex(ValueError, 'Unrelated'):
                trial.validate(Characters(), a, b, edit)
            changed[edit]['question'] = changed[edit]['question'].replace(changed[edit]['subject'], '另一个社')
            with self.assertRaises(ValueError):
                score.edited(rows, changed)

    def test_length_and_duplicate_interventions(self):
        prompts = [list(r['question']) for r in trial.rows()]
        for bad in (prompts, [prompts[0][1:], *prompts[1:]], prompts[:-1]):
            with self.assertRaises(ValueError):
                trial.validate(Characters(), prompts, bad, 0)
        with self.assertRaises(ValueError):
            trial.rows(1)
        with self.assertRaises(ValueError):
            score.edited(trial.rows(0), trial.rows(2))

    def test_compare_tracks_other_sequences(self):
        baseline = list(range(8))
        new = [10, 11, *baseline[2:]]
        self.assertEqual(trial.compare(baseline, new, 0), dict(target_changed=True, unrelated_changes=[1]))
        with self.assertRaises(ValueError):
            trial.compare(baseline, new[:-1], 0)

    def test_stability_not_success_and_borrowing_not_recall(self):
        groups, unique, labels = {}, {}, {}
        for edit in (None, *trial.TARGETS):
            group = groups[edit] = []
            for i, row in enumerate(trial.rows(edit)):
                key = f'edit-{i}' if i == edit else str(i)
                group.append((key, key))
                unique[key] = dict(row=row, complete=True, body=row['venue'])
                labels[key] = 'B' if i == edit else 'C'
        unique['edit-0']['body'] = '资料不足'
        labels['edit-0'] = 'U'
        labels['1'] = 'W'
        labels['edit-4'] = '-'
        unique['edit-4']['complete'] = False
        report = score.summarize(groups, unique, labels)
        self.assertEqual(report['pairs'], ['CU', 'CB', 'C-', 'CB'])
        self.assertEqual((report['both'], report['unchanged_tokens']), (1, 28))
        self.assertEqual((report['control_tokens'], report['control_correct_both']), (16, 12))
        for key in ('edit-0', 'edit-2', 'edit-4'):
            with self.assertRaises(ValueError):
                score.summarize(groups, unique, {**labels, key: 'C'})
        with self.assertRaises(ValueError):
            score.summarize(groups, unique, {})
