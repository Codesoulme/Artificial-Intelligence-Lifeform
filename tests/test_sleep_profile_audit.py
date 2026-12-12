import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts import build_spora_language_gate as gate_builder
from scripts import prepare_spora_sleep_profile as profile_prepare


class SleepProfileAuditTests(unittest.TestCase):
    def test_candidate_profile_is_isolated_and_uses_candidate_tensor(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            (source / 'learned-revision-state.json').write_text('{}', encoding='utf-8')
            (source / 'learned-revision-provenance.pt').write_bytes(b'provenance')
            (source / 'ledger-segments').mkdir()
            (source / 'ledger-segments' / 'segment.json').write_text(
                '{}',
                encoding='utf-8',
            )
            candidate = root / 'candidate.pt'
            candidate.write_bytes(b'candidate')
            gate = root / 'gate.json'
            gate.write_text(json.dumps({
                'tensor_candidate': {'gate': {'passed': True}},
            }), encoding='utf-8')
            output = root / 'isolated'
            profile_prepare.main(SimpleNamespace(
                source_profile=source,
                tensor_candidate=candidate,
                output_profile=output,
                gate=gate,
            ))
            self.assertEqual(
                (output / 'learned-revision-associations.pt').read_bytes(),
                b'candidate',
            )
            self.assertTrue(
                (output / 'ledger-segments' / 'segment.json').is_file()
            )
            manifest = json.loads(
                (output / 'sleep-profile-manifest.json').read_text(encoding='utf-8')
            )
            self.assertEqual(manifest['format'], 'spora-sleep-profile-v1')

    def test_language_gate_requires_machine_checks_and_manual_review(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scenarios = [
                {
                    'name': f'case-{index}',
                    'turns': [{'question': f'q-{turn}'} for turn in range(5)],
                }
                for index in range(60)
            ]
            dataset = root / 'data.json'
            dataset.write_text(json.dumps({'scenarios': scenarios}), encoding='utf-8')
            result = root / 'result.json'
            result.write_text(json.dumps({
                'summary': {
                    'parent': {
                        'scenarios': 60,
                        'turns': 300,
                        'checked_turns': 300,
                        'checked_passed': 290,
                        'truncated': 2,
                    },
                },
            }), encoding='utf-8')
            manual = root / 'manual.json'
            manual.write_text(json.dumps({
                'reviewed_turns': 300,
                'passed_turns': 280,
                'severe_repetition_rate': .04,
            }), encoding='utf-8')
            output = root / 'gate.json'
            gate_builder.main(SimpleNamespace(
                result=result,
                dataset=dataset,
                output=output,
                manual_review=manual,
                arm='parent',
            ))
            gate = json.loads(output.read_text(encoding='utf-8'))
            self.assertTrue(gate['automatic']['passed'])
            self.assertTrue(gate['manual']['provided'])
            self.assertTrue(gate['passed'])

            without_manual = root / 'without-manual.json'
            gate_builder.main(SimpleNamespace(
                result=result,
                dataset=dataset,
                output=without_manual,
                manual_review=None,
                arm='parent',
            ))
            rejected = json.loads(without_manual.read_text(encoding='utf-8'))
            self.assertFalse(rejected['passed'])


if __name__ == '__main__':
    unittest.main()
