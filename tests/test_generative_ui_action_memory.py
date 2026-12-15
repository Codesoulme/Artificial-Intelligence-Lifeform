import unittest

import torch

from scripts import audit_spora_ui_action_outcomes as outcomes
from scripts import audit_spora_ui_action_channel as channel
from scripts import verify_spora_ui_action_channel as execution
from spora.research_ui_action_memory import ActionMemory
from spora.research_ui_effects import EffectIndex


choice = outcomes.choice
recall = choice.recall


class ActionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.obs = {0: [('up', 'a'), ('down', 'b')], 1: [('up', 'a')], 2: [('up', 'b')]}

    def memory(self, active):
        return ActionMemory(('a', 'b'), self.obs, active)

    def test_provenance_conflict_and_rollback(self):
        initial = self.memory([0, 1])
        self.assertEqual(initial.recall('up', 'exact').sources, (0, 1))
        self.assertEqual(self.memory([1]).recall('up', 'exact').sources, (1,))
        self.assertIsNone(self.memory([1]).recall('ups', 'lexical'))
        self.assertIsNone(self.memory([0, 1, 2]).recall('up', 'lexical'))
        self.assertIsNone(self.memory([]).recall('up', 'exact'))
        self.assertIsNone(self.memory([0]).ordered(['down', 'down'], 'exact'))
        self.assertIsNone(self.memory([0]).ordered(['down', 'unknown'], 'exact'))
        for bad in ([0, 0], [True], [-1], [3]):
            with self.assertRaises(ValueError):
                self.memory(bad)
        with self.assertRaises(ValueError):
            ActionMemory(('x', 'y'), self.obs, [0])

    def test_ties_and_nonfinite(self):
        vectors = dict(up=torch.tensor([1., 0.]), down=torch.tensor([0., 1.]), query=torch.ones(2))
        index = self.memory([0])
        self.assertIsNone(index.recall('query', 'cosine', vectors))
        vectors['query'][0] = 3
        picked = index.recall('query', 'cosine', vectors)
        self.assertEqual((picked.label, picked.sources), ('a', (0,)))
        for bad in (float('nan'), float('inf'), 0.):
            vectors['query'].fill_(bad)
            with self.assertRaises(ValueError):
                index.recall('query', 'cosine', vectors)

    def test_no_target_input_or_partial_fill(self):
        rows = recall.capture.pairs()
        with self.assertRaises(ValueError):
            recall.capture.split('只想知道两个操作的区别。')
        index = ActionMemory(choice.LABELS, {}, [])
        vectors = {p: torch.zeros(2) for p in recall.capture.phrases()}
        baseline = [[None, None] for _ in rows]
        result = recall.evaluate(rows, baseline, index, vectors, 'cosine')
        self.assertEqual(result['actions'], baseline)
        self.assertEqual(result['used'], [])
        with self.assertRaises(ValueError):
            choice.options(index)

    def test_rotation_and_code_bias(self):
        values = torch.zeros(2, 4, 4)
        values[:, :, 0] = 4
        for shift in range(4):
            values[1, shift, (2 - shift) % 4] += 2
        self.assertEqual(choice.select(values, False), ([2], [False]))
        self.assertEqual(choice.select(values, True), ([2], [True]))
        self.assertEqual(choice.select(torch.zeros_like(values), True), ([None], [False]))
        values[1, 0, 0] = float('nan')
        with self.assertRaises(ValueError):
            choice.select(values, False)

    def test_single_effect_reversal(self):
        raw = torch.zeros(2, 4, 2, 4)
        raw[:, 1, 0, 0] = 10
        raw[1, 2, 0, 0] = 2
        raw[1, 2, 1, 1] = 2
        self.assertEqual(outcomes.rank(raw, True), ([2], [True]))
        self.assertEqual(outcomes.rank(raw, False), ([1], [False]))
        self.assertEqual(outcomes.rank(torch.zeros_like(raw), False), ([None], [False]))

    def test_opposites_scored_as_pairs(self):
        labels = [0, 0, 2, 2] * 8
        for group in choice.summarize(labels, [True] * 32):
            self.assertEqual(group, dict(exact=8, opposite_pairs=0, stable_correct=8))

    def test_channel_only_scores_the_utterance(self):
        mask = channel.suffix_mask(torch.tensor([1, 3]), torch.tensor([3, 4]), 5)
        self.assertEqual(mask.tolist(), [[True, True, False, False], [False, False, True, False]])
        with self.assertRaises(ValueError):
            channel.suffix_mask(torch.tensor([2]), torch.tensor([2]), 5)

    def test_channel_ties_and_unseen_requests(self):
        items = choice.cases() + [p for group in outcomes.EXTRA + channel.FRESH for p in group]
        self.assertEqual(len(set(items)), 64)
        items += sorted(set(recall.capture.phrases()) - set(items))
        scores = torch.full((len(items), 4), -2.)
        self.assertTrue(all(x is None for x in channel.evaluate(items, scores)['guesses'].values()))
        scores[range(64), torch.arange(64) % 4] = -1
        for group in channel.evaluate(items, scores)['groups']:
            self.assertEqual(group, dict(exact=16, opposite=8))
        scores[0, 0] = 1
        with self.assertRaises(ValueError):
            channel.evaluate(items, scores)

    def test_replayed_action_scope_and_withdrawal(self):
        rows = recall.spoken.dataset()[:8]
        evidence = dict(journal=[dict(body=dict(case=i, target=r)) for i, r in enumerate(rows)],
                        stages={name: dict(active=list(range(n, 8))) for name, n in
                                [('learned', 0), ('partial', 1), ('withdrawn', 8)]})
        samples = recall.observations(evidence['journal'])
        index = ActionMemory(choice.LABELS, samples, list(range(8)))
        references = choice.options(index)['combined']
        guesses = {p: None for p in recall.capture.phrases()}
        guesses.update({e.phrase: e.label for e in index.examples})
        effects = {cat: dict(effects=EffectIndex(cat, entries)) for cat, entries in (
            ('sort-v1', (('option-1', 'ascending'), ('option-0', 'descending'))),
            ('filter-v1', (('option-1', 'positive'), ('option-0', 'negative'))),
        )}
        baseline = [[None, None] for _ in recall.capture.pairs()]
        result = dict(guesses=guesses, references=references)
        stages = execution.replay(evidence, result, effects, baseline)
        self.assertEqual(stages['learned']['counts']['feedback']['correct'], 8)
        self.assertFalse(any(0 in ids for ids in stages['partial']['support'].values()))
        self.assertEqual(stages['initial'], stages['withdrawn'])
        with self.assertRaises(ValueError):
            execution.replay(evidence, dict(result, references=references[::-1]), effects, baseline)
        self.assertIsNone(execution.execute(['升序', '升序'], effects))
