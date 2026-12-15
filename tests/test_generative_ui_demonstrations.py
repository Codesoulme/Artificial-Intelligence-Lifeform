from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import audit_spora_ui_calibration as calibration
from scripts import audit_spora_ui_demonstrations as study
from scripts import collect_spora_ui_demonstrations as observations


demo = observations.demo


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'live.json'
        self.key = demo.Ed25519PrivateKey.generate()
        self.store = demo.open_state(self.path, observations.VERSION)
        self.records = [observations.record(self.store, self.key, 'letters', 'aB', i)
                        for i in range(2)]

    def restore(self, records, key=None):
        return observations.examples.Demonstrations(
            self.store, 'letters', records, public_key=(key or self.key).public_key(),
            signer=demo.SIGNER)

    def test_observed_io_and_label_are_bound_to_the_action(self):
        samples = self.restore(self.records[::-1]).active()
        self.assertEqual([s.result for s in samples], ['AB', 'ab'])
        for field, replacement in (('source', 'ab'), ('result', 'ab'), ('catalog', 'edges'),
                                   ('label', 'lower'), ('intent', 'option-1')):
            records = deepcopy(self.records)
            records[0]['example'][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.restore(records)

    def test_changed_receipt_and_untrusted_signer(self):
        records = deepcopy(self.records)
        records[0]['receipt']['signature'] = records[1]['receipt']['signature']
        with self.assertRaises(ValueError):
            self.restore(records)
        with self.assertRaises(ValueError):
            self.restore(self.records, demo.Ed25519PrivateKey.generate())

    def test_missing_duplicate_and_unmatched_probes(self):
        for rows in ([], self.records[:1], self.records[:1]*2):
            with self.assertRaises(ValueError):
                self.restore(rows)
        store = demo.open_state(self.path.with_name('mixed.json'), observations.VERSION)
        rows = [observations.record(store, self.key, 'letters', text, i)
                for i, text in enumerate(('aB', 'bA'))]
        with self.assertRaisesRegex(ValueError, 'shared input'):
            observations.examples.Demonstrations(
                store, 'letters', rows, public_key=self.key.public_key(), signer=demo.SIGNER)

    def test_one_withdrawal_invalidates_the_pair_for_existing_reader(self):
        reader = self.restore(self.records)
        self.assertEqual(len(reader.active()), 2)
        writer = demo.open_state(self.path, observations.VERSION)
        pair = observations.examples.Demonstrations(
            writer, 'letters', self.records, public_key=self.key.public_key(), signer=demo.SIGNER)
        session = demo.host.GenerativeUISession.restore(writer, self.records[1]['root'])
        pair.effects.withdraw(session.current.pending_action_event_id, self.key)
        self.assertEqual(reader.active(), ())
        self.assertEqual(self.restore(self.records).active(), ())

    def test_reopen_from_another_process(self):
        folder = self.path.parent / 'independent'
        subprocess.run([sys.executable, '-m', observations.__name__, str(folder)],
                       check=True, capture_output=True, cwd=Path(__file__).resolve().parents[1])
        examples = observations.replay(folder)
        for name, modes in examples.items():
            self.assertEqual(set(modes), {'observed', 'neutral'})
            self.assertEqual(len(set(s.result for s in modes['observed'])), 2)
            self.assertEqual(len(set(s.result for s in modes['neutral'])), 1)
            row = study.groups()[name][0]
            for mode in study.MODES:
                pairs = list(study.prompts(name, row, mode, examples))
                self.assertEqual([q for _, q in pairs], [row['question']]*2)
        with patch.object(observations, 'execute', return_value='incorrect'):
            with self.assertRaisesRegex(ValueError, 'Non-reproducible'):
                observations.replay(folder)


class CalibrationTests(unittest.TestCase):
    def test_no_anchor_or_prior_request_in_evaluation(self):
        source = study.previous.source
        earlier = {q for _, q, _ in source.single.TRAIN}
        for groups in (source.single.study.groups(), source.groups(), study.groups()):
            earlier.update(row['question'] for group in groups.values() for row in group)
        anchors = set(calibration.ANCHORS)
        self.assertEqual(len(anchors), 4)
        self.assertTrue(anchors.isdisjoint(earlier))
        for rows in calibration.batches().values():
            self.assertEqual(len(rows), 24)
            self.assertTrue((anchors | earlier).isdisjoint(r['question'] for r in rows))
        with patch.object(calibration, 'ANCHORS', (calibration.RELATIVE[0][0],)):
            with self.assertRaisesRegex(ValueError, 'Shared calibration text'):
                calibration.batches()

    def test_offsets_use_only_anchors_from_matching_history(self):
        probes = [-1., -3.]*4 + [-4., -1.]*4
        scores, offsets = calibration.adjust([-1., -2.]*2, [1, 0], probes)
        self.assertEqual(offsets, [2., -3.])
        self.assertEqual(scores, [0., -4., -1., 0.])
        self.assertEqual(calibration.adjust([-20., -2.], [1], probes)[1], offsets)

    def test_ties_abstain_without_execution(self):
        rows = calibration.batches()['edges']
        corrected, _ = calibration.adjust([-1., -2.]*len(rows),
                                          [r['previous'] for r in rows], [-1., -2.]*8)
        with patch.object(observations, 'execute') as execute:
            counts = study.evaluate('edges', rows, corrected)
            execute.assert_not_called()
        self.assertEqual(counts['policies']['incomplete'], 12)
        self.assertEqual(counts['exact'], 0)

    def test_invalid_history_and_scores(self):
        for invalid in (float('nan'), -float('inf'), float('inf'), 1., True):
            with self.assertRaises(ValueError):
                calibration.adjust([invalid, -1.], [0], [-1.]*16)
            with self.assertRaises(ValueError):
                calibration.adjust([-1.]*2, [0], [-1.]*15+[invalid])
            with self.assertRaises(ValueError):
                study.evaluate('edges', calibration.batches()['edges'], [-1.]*47+[invalid])
        for history, probes in (([False], 16), ([2], 16), ([1], 15), ([], 16)):
            with self.assertRaises(ValueError):
                calibration.adjust([-1.]*2, history, [-1.]*probes)
