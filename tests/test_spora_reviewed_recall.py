from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from scripts import spora_reviewed_recall as memory
from scripts.score_spora_reviewed_recall import summarize
from tests.test_spora_generation_trace import Tokenizer


class Tokens(Tokenizer):
    tokens = Tokenizer.tokens + ['地点未登记。'] + [memory.questions(name)[0] for name, _ in memory.CASES]


class ReviewedRecallTests(unittest.TestCase):
    def test_selective_withdrawal_and_reopen(self):
        with TemporaryDirectory() as folder:
            root, tok = Path(folder), Tokens()
            manifest = memory.collect(root, tok)
            old, current = memory.snapshots(root, tok, manifest)
            self.assertEqual((len(old), len(current)), (4, 2))
            service, pins = memory.open_snapshot(root, tok, manifest, 'withdrawn')
            _, stale = memory.open_snapshot(root, tok, manifest, 'allowed')
            with self.assertRaisesRegex(ValueError, 'head mismatch'):
                memory.read(service, stale)
            self.assertEqual(memory.read(service, pins), current)
            wrong = memory.review.Review(service.journal, tok, Ed25519PrivateKey.generate().public_key())
            with self.assertRaises(ValueError):
                memory.read(wrong, pins)
            with self.assertRaises(ValueError):
                memory.snapshots(root, tok, dict(manifest, withdrawn=manifest['allowed']))

    def test_inputs_have_only_eligible_records(self):
        data = {name: dict(text=venue, permission=name, observation=venue) for name, venue in memory.CASES}
        none = memory.inputs(data, 'none')
        full = memory.inputs(data, 'all')
        scoped = memory.inputs(data, 'scoped')
        for i in range(8):
            name, venue = memory.CASES[i//2]
            self.assertEqual(none[i]['dependencies'], [])
            self.assertEqual(len(full[i]['dependencies']), 4)
            self.assertEqual(scoped[i]['dependencies'], [[name, venue]])
            self.assertEqual(scoped[i]['question'], venue+'\n'+none[i]['question'])
        with self.assertRaises(ValueError):
            memory.inputs(data, 'unknown')

    def test_withdrawal_requires_recall_and_preservation(self):
        groups, unique, labels = {}, {}, {}
        for mode in ('all', 'scoped'):
            for prefix in ('batch-allowed-', 'batch-withdrawn-', 'cold-withdrawn-'):
                group = groups[prefix+mode] = []
                for i in range(8):
                    key = prefix+mode+str(i)
                    group.append((key, i))
                    venue = memory.CASES[i//2][1]
                    missing = i//2 in memory.TARGETS and prefix != 'batch-allowed-'
                    unique[key] = dict(venue=venue, body='不清楚' if missing else venue, complete=True)
                    labels[key] = 'U' if missing else 'C'
        full = summarize(groups, unique, labels)['paired']['all']
        self.assertEqual(full, dict(first=2, reworded=2, both=2, token_equal=8))
        with self.assertRaisesRegex(ValueError, 'Incomplete response'):
            summarize({**groups, 'batch-none': []}, unique, labels)
        labels['batch-allowed-all0'] = 'W'
        labels['cold-withdrawn-all3'] = '?'
        unique['batch-withdrawn-all6']['body'] += memory.CASES[0][1]
        flags = summarize(groups, unique, labels)['paired']['all']
        self.assertEqual((flags['first'], flags['reworded'], flags['both']), (0, 1, 0))
        unique['batch-withdrawn-all0']['body'] = memory.CASES[0][1]
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            summarize(groups, unique, labels)
        unique['batch-withdrawn-all0']['complete'] = False
        with self.assertRaisesRegex(ValueError, 'completion'):
            summarize(groups, unique, labels)
        labels['batch-withdrawn-all0'] = '-'
        labels.pop('batch-allowed-all0')
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            summarize(groups, unique, labels)
