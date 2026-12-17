from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import history_sites_cpu as cpu
from scripts import score_history_sites_cpu as audit


class CpuSiteTests(unittest.TestCase):
    def setUp(self):
        from scripts import score_spora_history_intervention as score
        self.score = score
        self.cases = list(score.probe.crossed_cases())[:2]
        self.prompts = {self.cases[0]['question']: 'prompt'}
        self.meta = dict(protocol='cpu-sites-v1', boundary=1)
        self.forward = lambda hidden, banks, site, key: hidden + 1
        reader = SimpleNamespace(forward=self.forward)
        self.chat = SimpleNamespace(decoder=SimpleNamespace(layer_indices=(5, 17), reader=reader))

    def capture(self, chat, question, args, expected, *, limit):
        self.assertEqual(limit, 1)
        sites = []
        if args:
            for index in (0, 1):
                delta = chat.decoder.reader.forward(0, (), index, None)
                sites.append(dict(address='a', bank='b', read='c', norm=delta, residual=str(delta)))
        p = .75 if args.get('target') == 7 and any(s['norm'] for s in sites) else .25
        probs = self.score.probe.torch.tensor([1 - p, p])
        return dict(steps=1, tokens=[int(p > .5)], prompt='prompt', logits=str(p), sites=sites), (probs, [])

    def run_pair(self, reverse, capture):
        def prepare(chat, case):
            return {'target': case['expected']}, [], case['expected']
        with (patch.object(self.score.probe, 'prepare', prepare),
              patch.object(self.score.probe, 'capture', capture)):
            return cpu.pair(self.score, self.chat, self.cases, 1, reverse)

    def test_reverse_pair_and_verification(self):
        runs = []
        for reverse in (False, True):
            rows = self.run_pair(reverse, self.capture)
            self.assertIs(self.chat.decoder.reader.forward, self.forward)
            meta = dict(self.meta, reverse=reverse)
            runs.append(dict(meta, digest=cpu.sites.signature([meta, self.cases]), rows=rows))
        args = self.meta, self.cases, self.prompts, self.score
        verified = audit.verify_pair(runs, *args)
        for mask, group in verified.items():
            self.assertEqual([row['first_tv'] for row in group], [0., 0. if mask == 'off' else .5])
        for change in (dict(reverse=False), dict(protocol='sites-v1'), dict(digest='other')):
            bad = deepcopy(runs)
            bad[1].update(change)
            with self.assertRaises(ValueError):
                audit.verify_pair(bad, *args)
        for field, value in [('first_tv', .1), ('tokens', [1, 0]), ('prompt', 'other'), ('sites', [])]:
            bad = deepcopy(runs)
            for run in bad:
                run['rows']['five'][1][field] = value
                with self.assertRaises(ValueError):
                    audit.verify_pair(bad, *args)

    def test_reverse_checkpoint_checks_only_completed_pairs_and_never_scores(self):
        rows = self.run_pair(False, self.capture)
        cases = self.cases + self.cases
        forward = dict(self.meta, reverse=False)
        forward['digest'] = cpu.sites.signature([forward, cases])
        forward['rows'] = {mask: group * 2 for mask, group in rows.items()}
        digest = cpu.sites.signature([dict(self.meta, reverse=True), cases])
        items = [{mask: group[i] for mask, group in rows.items()} for i in range(2)]
        pairs = [dict(mask='cpu', start=j, rows=deepcopy(items)) for j in (2, 0)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'probe.partial'
            args = forward, path, self.meta, cases, self.prompts, self.score
            for count in range(3):
                if count:
                    cpu.sites.save_progress(path, dict(protocol=digest, pairs=pairs[:count]))
                self.assertEqual(audit.check_progress(*args),
                                 dict(forward_pairs=2, matched_reverse_pairs=count, scored=False))
            cpu.sites.save_progress(path, dict(protocol=digest, pairs=pairs[::-1]))
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                audit.check_progress(*args)
            pairs[0]['rows'][0]['five']['logits'] = 'changed'
            cpu.sites.save_progress(path, dict(protocol=digest, pairs=pairs))
            with self.assertRaisesRegex(ValueError, 'differs at pair 1'):
                audit.check_progress(*args)

    def test_abort_restores_reader_and_detects_drift(self):
        for fail_at in (3, 7):
            calls = 0

            def capture(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == fail_at == 3:
                    raise ValueError('interrupted')
                trace, scores = self.capture(*args, **kwargs)
                if calls == fail_at:
                    trace['logits'] = 'changed'
                return trace, scores

            with self.assertRaisesRegex(ValueError, 'interrupted|First step changed'):
                self.run_pair(False, capture)
            self.assertIs(self.chat.decoder.reader.forward, self.forward)

    def test_cpu_resume_binds_direction_and_scope(self):
        torch = self.score.probe.torch
        chat = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *args, **kwargs: [1]))
        result = {mask: [dict(index=0), dict(index=1)] for mask in cpu.sites.MASKS}
        with (TemporaryDirectory() as folder, patch.object(torch.version, 'cuda', None),
              patch.object(self.score, 'verified_tokenizer', return_value=chat.tokenizer),
              patch.object(torch, 'set_num_threads'), patch.object(cpu, 'load_cpu', return_value=chat) as load,
              patch.object(cpu, 'pair', return_value=result) as sample):
            path = Path(folder) / 'result.json'
            argv = ['history_sites_cpu', str(path)]
            with (patch('sys.argv', argv), patch.object(cpu.sites, 'publish_result', side_effect=OSError),
                  self.assertRaises(OSError)):
                cpu.main()
            for flag in ('--reverse', '--full'):
                with patch('sys.argv', argv + ['--resume', flag]), self.assertRaises(ValueError):
                    cpu.main()
            with patch('sys.argv', argv + ['--resume']):
                cpu.main()
            self.assertEqual(json.loads(path.read_bytes())['rows'], result)
            load.assert_called_once()
            sample.assert_called_once()

    def test_reject_gpu_build(self):
        with (TemporaryDirectory() as folder, patch.object(self.score.probe.torch.version, 'cuda', 'test'),
              patch('sys.argv', ['history_sites_cpu', str(Path(folder) / 'probe.json')]),
              self.assertRaisesRegex(RuntimeError, 'CPU-only')):
            cpu.main()
