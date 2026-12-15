import unittest

from scripts import probe_spora_cutoff_roles as trial


class CutoffTests(unittest.TestCase):
    def test_calendar_versions(self):
        book = trial.book_fixture()
        for cutoff, expected in zip(trial.CUTOFFS, trial.EXPECTED, strict=True):
            for dates, role in [((cutoff, trial.FACT), 0), ((trial.FACT, cutoff), 1)]:
                self.assertEqual(trial.lookup(book, dates, role), expected)
                self.assertEqual(trial.lookup(book, dates, 1-role), 'missing')
                self.assertEqual(trial.lookup(book, dates, 2), 'unresolved')

    def test_wrong_address_is_not_a_correct_empty_lookup(self):
        rows = trial.inputs()
        labels = [r[2] for r in rows]
        exact = trial.metrics(rows, labels)
        swapped = trial.metrics(rows, [1-x if x < 2 else 2 for x in labels])
        for group, expected in [('seed', 4), ('added', 4), ('holdout', 4), ('regression', 2)]:
            self.assertEqual(exact[group]['triples'], expected)
            self.assertEqual(exact[group]['missing'], expected*2)
            self.assertEqual(swapped[group]['missing'], 0)
            self.assertEqual(swapped[group]['wrong_role'], expected*2)

    def test_withdraw_and_exclude_holdout_labels_from_fit(self):
        rows = trial.inputs()
        matrix = trial.torch.eye(len(rows))
        bank = {r[1]: v for r, v in zip(rows, matrix, strict=True)}
        result = trial.evaluate(rows, bank)
        self.assertEqual(result['withdrawn'], result['seed'])
        self.assertNotEqual(result['updated']['weights'], result['seed']['weights'])
        self.assertEqual(result['updated']['metrics']['holdout']['choices'], [0]*12)
        self.assertEqual(result['updated']['metrics']['added']['triples'], 4)
        with self.assertRaises(ValueError):
            trial.evaluate(rows, dict(reversed(list(bank.items()))))
