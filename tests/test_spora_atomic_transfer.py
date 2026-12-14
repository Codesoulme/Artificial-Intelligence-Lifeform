import unittest

from scripts import audit_spora_atomic_read as readout
from scripts import audit_spora_atomic_write as writer
from scripts import audit_spora_pointer_transfer as trial


class AtomicTransferTests(unittest.TestCase):
    def test_only_field_value_changes_between_streams(self):
        data = trial.read(trial.DATA)
        restored = [(key, rel, name, writer.PREFIX[rel] + value, replace)
                    for key, rel, name, value, replace in writer.stream(data)]
        self.assertEqual(restored, list(trial.suite.exposures(data)))

    def test_new_write_pairs_do_not_reuse_diagnostic_values(self):
        self.assertEqual(trial.file_sha256(writer.DATA), writer.PINS[writer.DATA])
        cases = list(writer.cases())
        groups = {s: [(a, b) for split, _, a, b in cases if s == split]
                  for s in ('diagnostic', 'heldout', 'aliases')}
        self.assertEqual([len(set(pairs)) for pairs in groups.values()], [16, 16, 8])
        seen = set()
        for pairs in groups.values():
            values = {v for pair in pairs for v in pair}
            self.assertFalse(values & seen)
            seen.update(values)

    def test_single_value_is_checked_against_its_own_encoding(self):
        probe = trial.matrix(trial.read(trial.DATA))[-1]
        evidence = {'kind': 'structured_memory_answer', 'identity_text': probe['name'], 'key': probe['key'],
                    'fact_text': probe['single'], 'relation_label': 'occupation', 'local_version': 2}
        self.assertTrue(readout.check(probe, evidence, []))
        self.assertFalse(trial.selection(probe, evidence, []))
        self.assertFalse(readout.check(probe, {**evidence, 'local_version': 3}, []))

    def test_unchanged_text_with_different_tail_fails_fallback(self):
        data = trial.read(trial.DATA)
        rows = []
        for probe in trial.matrix(data):
            result = {'answer': 'a', 'ended': True, 'token_ids': [1, 2]}
            arm = {'route': 'pointer' if 'values' in probe else 'fallback', 'result': result, 'ms': 1,
                   'both': True, 'ordered_once': True, 'extra': False, 'foreign': False, 'joined': False}
            rows.append({'correct': True, 'probe': probe, 'native': dict(arm), 'pointer': dict(arm)})
        self.assertTrue(trial.summarize(rows, [], data['gates'])['screen_pass'])
        rows[-1]['pointer']['result'] = {**result, 'token_ids': [3, 2]}
        summary = trial.summarize(rows, [], data['gates'])
        self.assertEqual(summary['fallback_changes'], 1)
        self.assertFalse(summary['screen_pass'])
