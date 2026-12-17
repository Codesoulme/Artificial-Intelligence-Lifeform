from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import history_site_ablation as sites


class SiteTests(unittest.TestCase):
    def test_path_changes_separate_stable_choice_from_stable_distribution(self):
        from scripts.score_history_sites import path_changes
        refs = [dict(question=mode, mode=mode, varied=varied, arm=arm)
                for mode in ('past', 'current') for varied in ('past', 'current')
                for arm in ('baseline', 'swap')]
        rows = {key: [] for key in sites.MASKS}
        for ref in refs:
            swapped = ref['arm'] == 'swap'
            target = swapped and ref['mode'] == ref['varied']
            for mask, enabled in sites.MASKS.items():
                readers = [dict(address='same', bank=swapped, read=target, residual=target and j in enabled)
                           for j in range(2)]
                rows[mask].append(dict(sites=readers, logits=target and bool(enabled),
                                       tokens=[int(target and mask == 'both')]))
        changes = path_changes(rows, refs)
        for mode in ('past', 'current'):
            switch = changes[mode + ':switch']
            self.assertEqual(switch['pairs'], 1)
            self.assertEqual(switch['outputs']['five'], dict(five=1, seventeen=0, logits=1, first=0))
            self.assertEqual(switch['outputs']['both']['first'], 1)
            self.assertEqual(switch['outputs']['off']['logits'], 0)
            control = changes[mode + ':control']
            self.assertEqual(control['inputs']['seventeen'], dict(address=0, bank=1, read=0))
            self.assertEqual(control['outputs']['both']['logits'], 0)
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            path_changes(rows, refs[::-1])

    def test_switch_direction_is_by_value_not_order(self):
        from scripts.score_history_sites import contrasts
        refs = [dict(question='q', mode='past', varied=v, expected=w)
                for v, w in [('past', 7), ('past', 4), ('current', 0), ('current', 0)]]
        traces = [dict(first_tv=tv, boundary=dict(probability=p, rank=r, greedy=g))
                  for tv, p, r, g in [(0, .75, 1, 9), (.5, .25, 2, 1),
                                      (0, .5, 1, 9), (.1, .4, 2, 1)]]
        result = contrasts({key: traces for key in sites.MASKS}, refs, 9)
        switch, = result['five']['switches']
        self.assertTrue(switch['higher'] and switch['better_rank'])
        self.assertTrue(switch['yogurt_first'])
        self.assertFalse(switch['soy_first'])
        self.assertEqual(result['five']['controls'], [dict(question='q', tv=.1)])
        self.assertEqual(result['interaction'], [0.] * 4)

    def test_answer_requires_matching_step_and_valid_stop(self):
        from scripts.score_history_sites import answers
        tok = Mock(eos_token_id=0)
        tok.encode.return_value = [9]
        tok.decode.return_value = '</think>酸奶'
        refs = [dict(question='小雨以前喜欢喝什么？', mode='past', varied='past', expected=w)
                for w in (4, 7)]
        step = dict(tokens=[9], steps=1, logits='a', first_tv=0.)
        steps = {mask: [step, step] for mask in ('five', 'seventeen')}
        row = dict(step, tokens=[9, 1, 0], steps=3, status='酸奶')
        data = dict(protocol='sites-v1', sources=list(sites.ARCHIVES), limit=96,
                    reverse=False, peak=10, reserved=12,
                    rows={mask: [row.copy(), row.copy()] for mask in steps})
        report = answers(data, steps, refs, tok)['five']
        self.assertEqual(report['groups']['all']['correct'], 1)
        self.assertEqual(report['pairs']['past:switch']['both_correct'], 0)
        for change in (dict(logits='b'), dict(tokens=[9, 1], steps=2),
                       dict(tokens=[9, 0, 0]), dict(status='豆浆')):
            bad = deepcopy(data)
            bad['rows']['five'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                answers(bad, steps, refs, tok)

    def test_answer_changes_are_paired_and_off_is_not_replicated(self):
        from scripts.score_history_sites import compare_answers, score
        tok = Mock(eos_token_id=0)
        tok.encode.return_value = [9]
        tok.decode.side_effect = lambda ids, **kwargs: '</think>answer' if ids[0] == 9 else 'unfinished'
        refs = [dict(question='q', mode='past', varied=varied, expected=word,
                     tokens=[9, 1, 0], status=label, first_tv=0.)
                for varied, word, label in [('past', 4, '豆浆'), ('past', 7, 'ambiguous'),
                                             ('current', 0, '茶'), ('current', 0, '豆浆')]]
        single = deepcopy(refs)
        single[0].update(tokens=[1] * 96, status='truncated')
        single[1].update(status='酸奶')
        singles = dict(five=score.summarize_crossed(single, tok))
        off = {'q': dict(question='q', arm='off', tokens=[1] * 96, status='truncated')}
        report = compare_answers(singles, refs, off, tok)
        self.assertEqual(report['relative_to_both']['five'], dict(gained=1, retained=1, lost=1, neither=1))
        self.assertEqual(report['off']['n'], 1)
        self.assertEqual(report['off']['truncated:no_boundary'], 1)
        self.assertNotIn('correct', report['off'])
        with self.assertRaisesRegex(ValueError, 'no-memory'):
            compare_answers(singles, refs, {}, tok)
        singles['five']['observations'].reverse()
        with self.assertRaisesRegex(ValueError, 'Unmatched answer'):
            compare_answers(singles, refs, off, tok)

    def test_reject_damaged_or_incompatible_progress(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'probe.partial'
            plan = [('off', 0), ('off', 2)]
            pair = dict(mask='off', start=0, rows=[1, 2])
            state = dict(protocol='v1', pairs=[pair])
            sites.save_progress(path, state)
            self.assertEqual(sites.restore(path, 'v1', plan), state)
            for version, order in [('v2', plan), ('v1', plan[::-1])]:
                with self.assertRaises(ValueError):
                    sites.restore(path, version, order)
            saved = json.loads(path.read_bytes())
            saved['state']['pairs'][0]['rows'][1] = 3
            path.write_text(json.dumps(saved), encoding='utf-8')
            with self.assertRaises(ValueError):
                sites.restore(path, 'v1', plan)
            pair['rows'].pop()
            sites.save_progress(path, state)
            with self.assertRaises(ValueError):
                sites.restore(path, 'v1', plan)

    def test_failed_writes_keep_last_checkpoint_and_allow_publication_retry(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / 'probe.json'
            progress = Path(folder) / 'probe.json.partial'
            state = dict(protocol='v1', pairs=[])
            sites.save_progress(progress, state)
            result = dict(rows=[1, 2])
            with patch.object(sites.os, 'fsync', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    sites.save_progress(progress, dict(state, peak=10))
                with self.assertRaises(OSError):
                    sites.publish_result(output, progress, result)
            self.assertEqual(list(Path(folder).iterdir()), [progress])
            self.assertEqual(sites.restore(progress, 'v1', []), state)
            sites.publish_result(output, progress, result)
            self.assertEqual(list(Path(folder).iterdir()), [output])
            self.assertEqual(json.loads(output.read_bytes()), result)

    def test_publish_never_overwrites_a_competing_result(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / 'probe.json'
            progress = Path(folder) / 'probe.json.partial'
            sites.save_progress(progress, dict(protocol='v1', pairs=[]))
            sites.write_atomic(output, {'original': True}, replace=False)
            with self.assertRaises(FileExistsError):
                sites.publish_result(output, progress, {'original': False})
            self.assertEqual(json.loads(output.read_bytes()), {'original': True})
            self.assertCountEqual(Path(folder).iterdir(), [output, progress])

    def test_interruption_replays_only_unfinished_pairs(self):
        from scripts import score_spora_history_intervention as score
        torch = score.probe.torch
        refs = [dict(question=str(i // 2), index=i) for i in range(4)]
        off = {'0': None, '1': None}
        calls = []

        def sample(probe, chat, mask, ref, base, boundary, limit):
            i = ref['index']
            calls.append((mask, i))
            if len(calls) == 4:
                raise RuntimeError('interrupted')
            p = torch.tensor([.25, .75] if i % 2 else [.75, .25])
            first = int(p.argmax())
            return dict(tokens=[first], index=i, mask=mask,
                        boundary=dict(**sites.boundary_stats(p, boundary, first),
                                      greedy=first, tied_top=1)), p

        with (TemporaryDirectory() as folder, patch.object(sites, 'measure', sample),
              patch.object(score.probe, 'progress'),
              patch.object(torch.cuda, 'max_memory_allocated', return_value=10) as peak,
              patch.object(torch.cuda, 'max_memory_reserved', return_value=15)):
            results = []
            for reverse in (False, True):
                calls.clear()
                peak.return_value = 10
                args = (score, None, off, refs, 1, reverse)
                path = Path(folder) / 'probe.partial'
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    sites.run(*args, progress=path, resume=False)
                with self.assertRaises(ValueError):
                    sites.run(*args[:-1], not reverse, progress=path, resume=True)
                peak.return_value = 8
                rows, high, reserved = sites.run(*args, progress=path, resume=True)
                self.assertEqual((high, reserved), (10, 15))
                self.assertEqual(calls[2:4], calls[4:6])
                self.assertEqual(len(calls), 18)
                self.assertEqual(len(set(calls)), 16)
                self.assertEqual(sites.run(*args, progress=path, resume=True),
                                 (rows, high, reserved))
                self.assertEqual(len(calls), 18)
                expected, _, _ = sites.run(*args, progress=path, resume=False)
                self.assertEqual(rows, expected)
                for group in rows.values():
                    self.assertEqual([r['first_tv'] for r in group], [0, .5, 0, .5])
                results.append(rows)
            self.assertEqual(*results)

    def test_masks_and_exception_restore(self):
        original = Mock(return_value='changed')
        decoder = SimpleNamespace(layer_indices=(5, 17), reader=SimpleNamespace(forward=original))
        for mask, enabled in sites.MASKS.items():
            original.reset_mock()
            with self.assertRaisesRegex(ValueError, 'Unexpected reader site'):
                with sites.intervene(decoder, mask):
                    for _ in range(3):
                        for index in (0, 1):
                            out = decoder.reader.forward('input', (), index, None)
                            self.assertEqual(out, 'changed' if index in enabled else 'input')
                    decoder.reader.forward('input', (), 2, None)
            self.assertIs(decoder.reader.forward, original)
            self.assertEqual(original.call_count, 3 * len(enabled))
        decoder.layer_indices = (17, 5)
        with self.assertRaisesRegex(ValueError, 'layers'), sites.intervene(decoder, 'both'):
            self.fail('reversed layers')

    def test_endpoints_and_inputs(self):
        site = dict(address='a', bank='b', read='r', norm=1., residual='d')
        ref = dict(prompt='p', expected=4, prediction=4, sites=[site, site],
                   logits='on', steps=1, tokens=[7])
        off = dict(ref, sites=[], logits='off', prediction=None, tokens=[8])
        sites.check_trace('both', ref, ref, off)
        zero = dict(site, norm=0., residual='zero')
        disabled = dict(off, prediction=4, sites=[zero, zero])
        sites.check_trace('off', disabled, ref, off)
        sites.check_trace('seventeen', dict(ref, sites=[zero, dict(site, residual='new')]), ref, off)
        for mask, bad in [('off', dict(disabled, logits='on')), ('both', dict(ref, tokens=[8])),
                          ('five', ref), ('seventeen', disabled),
                          ('five', dict(ref, sites=[dict(site, residual='new'), zero]))]:
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                sites.check_trace(mask, bad, ref, off)
        for key in ('address', 'bank', 'read'):
            bad = deepcopy(disabled)
            bad['sites'][1][key] = 'other'
            with self.assertRaisesRegex(ValueError, 'inputs'):
                sites.check_trace('off', bad, ref, off)
