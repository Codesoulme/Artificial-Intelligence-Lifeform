import unittest
from unittest.mock import patch

from scripts import probe_spora_cutoff_spans as trial


class CutoffSpanTests(unittest.TestCase):
    def test_focus_is_independent_of_position(self):
        a = trial.views('根据甲日的副本，查乙日的票数。')
        b = trial.views('查甲日的票数，根据乙日的副本。')
        self.assertEqual(a['local'], ['根据【日期】的副本', '查【日期】的票数'])
        self.assertEqual(a['local'], b['local'][::-1])
        self.assertEqual(a['marked'][1], '根据日期的副本，查【日期】的票数。')
        self.assertEqual(trial.views('查甲日与乙日。')['local'], ['查【日期】与日期', '查日期与【日期】'])

    def test_conflicting_roles_do_not_count_as_understanding_comparison(self):
        rows = trial.inputs()[:3]
        scores = trial.torch.eye(3)[[[0, 1], [1, 0], [1, 1]], :]
        roles, decisions = trial.decode(scores)
        metric = trial.summarize(rows, decisions, roles)['seed']
        self.assertEqual(metric['pairs'], 1)
        self.assertEqual(metric['triples'], 1)
        self.assertEqual(metric['conflicts'], 1)
        self.assertEqual(metric['strict_triples'], 0)

    def test_wrong_dates_and_false_selection(self):
        rows = trial.inputs()[:3]
        metric = trial.summarize(rows, [1, 0, 1])['seed']
        self.assertEqual(metric['false_empty'], 4)
        self.assertEqual(metric['missing'], 0)
        self.assertEqual(metric['false_selection'], 1)

    def test_only_active_prompts_enter_fit_and_rollback_is_exact(self):
        rows = trial.inputs()
        prompts = trial.prompts(rows)
        bank = dict(zip(prompts, trial.torch.eye(len(prompts)), strict=True))
        with patch.object(trial.base.owner, 'fit_roles', wraps=trial.base.owner.fit_roles) as fit:
            result = trial.evaluate(rows, bank)
        for index, mode in enumerate(('whole', 'marked', 'local')):
            self.assertEqual(result[mode]['seed'], result[mode]['withdrawn'])
            self.assertNotEqual(result[mode]['seed']['weights'], result[mode]['updated']['weights'])
            for offset, count in enumerate((12, 24, 12)):
                texts = [s for row in rows[:count] for s in trial.views(row[1])[mode]]
                self.assertEqual(fit.call_args_list[index*3+offset].args[0].argmax(1).tolist(),
                                 [prompts.index(s) for s in texts])
        with self.assertRaises(ValueError):
            trial.evaluate(rows, dict(reversed(list(bank.items()))))
