import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts import audit_spora_ui_pointer_retention as retention
from spora.research_ui_effects import EffectIndex, learn_effects


audit = retention.audit
demo = audit.demo
experiment = audit.experiment
pilot = audit.pilot
heads = pilot.heads


class PointerTests(unittest.TestCase):
    def setUp(self):
        self.rows = pilot.dataset()
        self.x = torch.randn(len(self.rows), 5, 16, generator=torch.Generator().manual_seed(23))
        self.parent = pilot.train(self.rows, self.x, [])

    def test_catalog_permutations_and_ties(self):
        row = self.rows[0]
        pilot.score([row], self.x[:1], self.parent)
        labels = row['labels']
        with self.assertRaises(ValueError):
            heads.predict(self.parent, self.x[0], labels[:3] + labels[:1])
        tied = {k: torch.zeros_like(v) for k, v in self.parent.items()}
        self.assertIsNone(heads.predict(tied, self.x[0], labels)['layout'])
        tied['mode_b'][1] = 1
        self.assertIsNone(heads.predict(tied, self.x[0], labels)['selected'])
        self.x[0, 1, 0] = float('nan')
        with self.assertRaises(ValueError):
            heads.predict(self.parent, self.x[0], labels)
        with self.assertRaises(ValueError):
            pilot.train(self.rows, self.x, [])

    def test_isolation_and_rollback(self):
        for invalid in ([96, 96], [0], [104], [-1], [False]):
            with self.assertRaises(ValueError):
                experiment.update(self.parent, self.rows, self.x, invalid)
        updated = experiment.update(self.parent, self.rows, self.x, [96, 97])
        original = pilot.score(self.rows, self.x, self.parent)[0]
        after = pilot.score(self.rows, self.x, updated)[0]
        for a, b in zip(original, after, strict=True):
            self.assertEqual(a['layout'] == 'text', b['layout'] == 'text')
        restored = experiment.update(self.parent, self.rows, self.x, [])
        self.assertEqual(restored.keys(), self.parent.keys())
        for k, v in self.parent.items():
            self.assertTrue(torch.equal(restored[k], v))
            self.assertIsNot(restored[k], v)

    def test_selective_update_ignores_unseen_targets_and_preserves_correct_component(self):
        before = [dict(layout=r['layout'], selected=r['selected']) for r in self.rows]
        before[96]['layout'] = 'col'
        self.rows[-1]['layout'] = 'row'
        updated = retention.selective(self.parent, self.rows, self.x, before, [96])
        self.assertTrue(torch.equal(updated['slot_w'], self.parent['slot_w']))
        self.assertIn('direction', updated)
        before[96]['layout'] = 'row'
        before[96]['selected'] = None
        updated = retention.selective(self.parent, self.rows, self.x, before, [96])
        self.assertNotIn('direction', updated)
        restored = retention.selective(self.parent, self.rows, self.x, before, [])
        self.assertTrue(torch.equal(restored['slot_w'], self.parent['slot_w']))
        with self.assertRaises(ValueError):
            retention.selective(self.parent, self.rows, self.x, before, [104])

    def test_parameter_changes_even_with_replaced_digest(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'learned.pt'
            torch.save(self.parent, path)
            checksum = audit.digest(path)
            audit.check_head(path, self.parent, checksum)
            torch.save(dict(self.parent, mode_b=self.parent['mode_b'] + 1), path)
            with self.assertRaisesRegex(ValueError, 'digest'):
                audit.check_head(path, self.parent, checksum)
            with self.assertRaisesRegex(ValueError, 'parameters'):
                audit.check_head(path, self.parent, audit.digest(path))

    def test_signed_pair_and_stage_dependencies(self):
        key = demo.Ed25519PrivateKey.generate()
        public = key.public_key()
        effects = {cat: dict(effects=EffectIndex(cat, entries)) for cat, entries in (
            ('sort-v1', (('option-1', 'ascending'), ('option-0', 'descending'))),
            ('filter-v1', (('option-1', 'positive'), ('option-0', 'negative'))),
        )}
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'ledger.json'
            store = demo.open_state(path, demo.DIGEST)
            indices = [96, 97]
            journal = [experiment.execute(store, key, i, self.rows[i], effects) for i in indices]
            session = demo.host.GenerativeUISession.restore(store, 'feedback-96-0')
            for catalog in effects:
                pair = (session, demo.sign(session, catalog, key))
                options = dict(catalog=catalog, public_key=public, signer=demo.SIGNER)
                if catalog == 'sort-v1':
                    self.assertEqual(learn_effects([pair], **options).suggest(catalog, 'ascending'), 'option-1')
                else:
                    with self.assertRaisesRegex(ValueError, 'catalog action'):
                        learn_effects([pair], **options)
            report = dict(public_key=public.public_bytes(demo.Encoding.Raw, demo.PublicFormat.Raw).hex(),
                          stages={}, journal=journal)
            for n, name in enumerate(audit.STAGES):
                if n:
                    i = indices[n-1]
                    proofs = experiment.verified(store, public, self.rows[i], i, journal[n-1])
                    live, action, _, _ = proofs[0]
                    live.withdraw(action, key)
                report['stages'][name] = dict(active=indices[n:], ledger_count=16+n,
                                              head=store.state.ledger_head_hash)
            data = json.loads(path.read_bytes())
            audit.replay_ledger(data, report, self.rows, indices)
            report['stages']['partial']['active'] = []
            with self.assertRaisesRegex(ValueError, 'dependencies'):
                audit.replay_ledger(data, report, self.rows, indices)
            report['stages']['partial']['active'] = [97]
            journal[0]['body']['records'][0]['result'].reverse()
            with self.assertRaisesRegex(ValueError, 'Unbound'):
                audit.replay_ledger(data, report, self.rows, indices)
            journal.pop()
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                audit.replay_ledger(data, report, self.rows, indices)
