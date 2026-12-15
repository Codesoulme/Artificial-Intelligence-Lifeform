from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts import audit_spora_ui_roles as audit
from scripts import check_spora_ui_choice_bias as bias


roles = audit.roles
single = audit.single
demo = audit.demo


class RoleTransferTests(unittest.TestCase):
    def test_constant_policy_despite_half_correct(self):
        cases = audit.capture.groups()['unseen']
        for pair, name in bias.POLICIES.items():
            results = [dict(choice=pair[r['previous']], correct=pair[r['previous']] == r['expected'])
                       for r in cases]
            stats = bias.profile(cases, results)
            self.assertEqual(stats['constant'], name)
            self.assertEqual(stats['exact'], len(cases) // 2)
        good = [dict(choice=r['expected'], correct=True) for r in cases]
        self.assertIsNone(bias.profile(cases, good)['constant'])
        with self.assertRaises(ValueError):
            bias.profile(cases[:-1], good[:-1])
        with self.assertRaises(ValueError):
            bias.profile(cases[:16], good[:16])
        good[0]['correct'] = False
        with self.assertRaises(ValueError):
            bias.profile(cases, good)

    def test_bind_only_exact_mentions_and_keep_negation(self):
        raw, masked = roles.prompts(('sum+', 'avg.'), 1, 'not sum+, avg. please')
        self.assertIn('not sum+, avg. please', raw)
        self.assertEqual(masked.splitlines()[1], '请求：not 乙项, 甲项 please')
        reversed_labels = roles.prompts(('avg.', 'sum+'), 0, 'not sum+, avg. please')
        self.assertEqual((raw, masked), reversed_labels)
        self.assertIn('avgX', roles.prompts(('sum+', 'avg.'), 0, 'not avgX')[1])
        for labels, previous, q in [(('a', 'aa'), 0, 'aa'), (('a', 'b'), True, 'a'),
                                    (('a', 'b'), 0, '甲项'), (('a', 'b'), -1, 'b')]:
            with self.assertRaises(ValueError):
                roles.prompts(labels, previous, q)

    def test_holdout_after_binding(self):
        seen = set()
        for name, rows in audit.capture.groups().items():
            labels = audit.capture.NEW if name == 'unseen' else single.LABELS
            prompts = {t for r in rows for t in roles.prompts(labels, r['previous'], r['question'])}
            self.assertFalse(prompts & seen)
            seen.update(prompts)

    def test_paired_only_and_rollback(self):
        with TemporaryDirectory() as folder:
            store = demo.open_state(Path(folder) / 'ledger.json', single.VERSION)
            tool, owner = (demo.Ed25519PrivateKey.generate() for _ in range(2))
            learner = single.learner(tool.public_key(), owner.public_key())
            vectors = {'choose': torch.tensor([1., 0., 1., 0., 0., 1., 0., 1.])}

            def confirm(index, previous, target):
                single.record(store, learner, tool, owner, vectors, index, (previous, 'choose', target))
                return store.state.ledger_events[-1]['event_id']

            confirm(0, 0, 0)
            self.assertEqual(roles.fit(learner, store, vectors), {})
            second = confirm(1, 1, 0)
            heads = roles.fit(learner, store, vectors)
            self.assertEqual(set(heads), set(roles.VIEWS))
            for head in heads.values():
                self.assertEqual([head.sign(x) for x in torch.eye(2)], [1, -1])
            with self.assertRaisesRegex(ValueError, 'confirmation'):
                roles.fit(learner, store, {'choose': vectors['choose'] * 2})
            conflicting = confirm(2, 0, 1)
            self.assertFalse(roles.fit(learner, store, vectors))
            learner.withdraw(store, conflicting, owner)
            restored = roles.fit(learner, store, vectors)
            self.assertTrue(torch.equal(restored['roles'].weight, heads['roles'].weight))
            learner.withdraw(store, second, owner)
            self.assertFalse(roles.fit(learner, store, vectors))

    def test_reloaded_ui_runs_selected_effect(self):
        self.assertEqual(audit.revision(1, 'switch', lambda p: 1-p), 20)
        self.assertEqual(audit.revision(1, 'stay', lambda p: p), 5)
        self.assertIsNone(audit.revision(0, 'unknown', lambda p: None))
        with self.assertRaises(ValueError):
            audit.execute(-1)
