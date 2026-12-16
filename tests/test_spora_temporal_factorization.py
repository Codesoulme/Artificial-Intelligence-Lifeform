import unittest

from scripts import probe_spora_temporal_factorization as trial


class TemporalFactorizationTests(unittest.TestCase):
    def test_balanced_queries_have_separate_role_and_intent_labels(self):
        rows = trial.inputs()
        for group, scenarios in [('seed', 3), ('added', 3), ('holdout', 6)]:
            block = [row for row in rows if row[0] == group]
            self.assertEqual(len(block), scenarios * 4)
            self.assertEqual([row[3] for row in block], [0, 0, 1, 2] * scenarios)
            expected = [(0, 1), (1, 0), (1, 1), (0, 0)] * scenarios
            if group == 'holdout':
                self.assertIn('乙日日终那份参观册', block[-4][1])
                expected[-4] = (1, 0)
            self.assertEqual([row[2] for row in block], expected)
            self.assertEqual(len({row[1] for row in block}), len(block))

    def test_query_generation_has_both_date_markers_and_local_views(self):
        rows = trial.inputs()
        bank = {prompt: trial.torch.ones(4) for prompt in trial.prompts(rows)}
        local, whole, roles, intents = trial.dataset(rows, bank)
        self.assertEqual(local.shape, (48, 2, 4))
        self.assertEqual(whole.shape, (48, 4))
        self.assertEqual(roles[2], (1, 1))
        self.assertEqual(roles[3], (0, 0))
        self.assertEqual(intents[:4], [0, 0, 1, 2])

    def test_full_template_requires_all_four_decisions(self):
        rows = trial.inputs()[:4]
        role_targets = [row[2] for row in rows]
        perfect = trial.metric(rows, role_targets, [row[3] for row in rows])
        self.assertEqual(perfect['seed']['final_correct'], 4)
        self.assertEqual(perfect['seed']['complete_templates'], 1)
        broken = trial.metric(rows, role_targets, [0, 0, 1, 1])
        self.assertEqual(broken['seed']['final_correct'], 3)
        self.assertEqual(broken['seed']['complete_templates'], 0)

    def test_tuple_and_list_role_predictions_are_normalized(self):
        rows = trial.inputs()[:4]
        from_torch = [[0, 1], [1, 0], [1, 1], [0, 0]]
        perfect = trial.metric(rows, from_torch, [0, 0, 1, 2])
        self.assertEqual(perfect['seed']['role_exact'], 4)
        self.assertEqual(perfect['seed']['final_correct'], 4)

    def test_empty_lookup_is_not_a_conflict_or_a_success(self):
        rows = trial.inputs()[:4]
        scores = trial.metric(rows, [[1, 0], [1, 1], [1, 1], [0, 0]], [0, 0, 1, 2])['seed']
        self.assertEqual(scores['selected'], [[None], [], ['revision', 'other'], ['initial', 'revision']])
        self.assertEqual((scores['false_empty'], scores['conflicts'], scores['final_correct']), (1, 1, 2))
        with self.assertRaises(ValueError):
            trial.metric(rows[::-1], [r[2] for r in rows], [0, 0, 1, 2])

    def test_center_and_both_heads_use_active_rows_only(self):
        rows = trial.inputs()
        texts = trial.prompts(rows)
        matrix = trial.torch.eye(len(texts))
        bank = dict(zip(texts, matrix, strict=True))
        base = trial.evaluate(rows, bank)
        for s in set(trial.prompts(rows[24:])) - set(trial.prompts(rows[:24])):
            bank[s] = bank[s] + 1
        changed = trial.evaluate(rows, bank)
        for name, arm in base.items():
            self.assertEqual(arm['seed'], arm['withdrawn'])
            for key in ('role', 'intent'):
                self.assertNotEqual(arm['seed'][key], arm['updated'][key])
                self.assertEqual(arm['updated'][key], changed[name]['updated'][key])

    def test_historical_comparisons_include_both_types(self):
        rows = trial.regressions()
        self.assertEqual(len(rows), 138)
        self.assertEqual([row[2] for row in rows[2:12:3]], [(1, 1), (0, 0)]*2)
        for group in ('joined', 'split'):
            block = [r for r in rows if r[0] == group]
            self.assertEqual([r[3] for r in block], [0, 0, 1, 0, 0, 2]*4)
