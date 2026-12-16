from collections import Counter
import unittest

from scripts import audit_spora_budget_prefix as audit
from tests.test_spora_generation_trace import Tokenizer


def reference_tail(seq):
    # Prefix function on reversed tokens: shortest period of every suffix.
    rev = seq[::-1]
    borders = [0]*len(seq)
    longest = 0
    for i in range(1, len(seq)):
        j = borders[i-1]
        while j and rev[i] != rev[j]:
            j = borders[j-1]
        borders[i] = j + (rev[i] == rev[j])
        if i+1 >= 3*(i+1-borders[i]):
            longest = i+1
    return longest


def independent_counts(prefix, full):
    counts = Counter(tuple(prefix[i-3:i+1]) for i in range(3, len(prefix)))
    duplicates = sum(n-1 for n in counts.values())
    new = 0
    for i in range(len(prefix), len(full)):
        part = tuple(full[i-3:i+1])
        new += not counts[part]
        counts[part] += 1
    return duplicates, new


class PrefixTests(unittest.TestCase):
    def test_partial_cycle_and_broken_copy(self):
        for ids, expected in [([4]+[1, 2]*3+[1], 7), ([3]*32, 32),
                              ([1, 2]*2+[1], 0), ([1, 2]*5+[3], 0)]:
            self.assertEqual(audit.periodic_tail(ids), expected)
            self.assertEqual(reference_tail(ids), expected)

    def test_cross_boundary_and_duplicates(self):
        row = audit.measure([1, 2, 3, 4], [1, 2, 3, 4]*3)
        self.assertEqual((row['new'], row['added']), (3, 8))

    def test_completion_and_stage(self):
        tok = Tokenizer()
        self.assertEqual(audit.stage(tok, [3, 2, 5], 3), 'before')
        self.assertEqual(audit.stage(tok, [3, 2, 4], 3), 'body')
        self.assertEqual(audit.stage(tok, [3, 2, 4, 0], 4), 'complete')
        for seq in ([3, 0], [3, 0, 4], [3, 2, 2], [3]):
            with self.assertRaises(ValueError):
                audit.stage(tok, seq, 3)

    def test_only_originally_unfinished(self):
        a = dict(prefill=[], sequences=[[3, 2, 4, 0]]*7+[[3]*512])
        b = dict(prefill=[], sequences=a['sequences'][:7]+[[3]*512+[2, 4, 0]])
        batch = [('probe', 768, a, b)]
        result = audit.aggregate(Tokenizer(), batch)
        self.assertEqual(result['excluded'], {'probe': 7})
        self.assertEqual(result['groups']['probe/before/complete']['added'], 2)
        b['sequences'][-1][100] = 4
        with self.assertRaisesRegex(ValueError, 'prefix'):
            audit.aggregate(Tokenizer(), batch)

    @unittest.skipUnless((audit.RUNS/'spora-mention-budget-v1-20261216/result.json').exists(),
                         'Local sealed runs required')
    def test_sealed_recount(self):
        from scripts.deepseek_local_baseline import AutoTokenizer, MODEL
        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
        rows = Counter()
        for task, _, old, new in audit.batches():
            for short, long in zip(old['sequences'], new['sequences'], strict=True):
                if short[-1] == tok.eos_token_id:
                    self.assertEqual(short, long)
                    continue
                self.assertEqual(short, long[:512])
                ended = long[-1] == tok.eos_token_id
                ids = long[:-1] if ended else long
                row = audit.measure(short, ids)
                dup, fresh = independent_counts(short, ids)
                self.assertAlmostEqual(row['repeated'], dup/509)
                self.assertEqual(row['new'], fresh)
                self.assertEqual(row['tail'], reference_tail(short))
                self.assertEqual(row['final_tail'], reference_tail(ids))
                rows[task, ended] += 1
        self.assertEqual(rows, {('mention', True): 1, ('mention', False): 12,
                                ('receipt_a', True): 4, ('receipt_a', False): 3})
