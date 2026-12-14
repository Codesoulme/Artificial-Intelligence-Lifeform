import json
import unittest

from scripts.audit_spora_generative_ui_constrained import FORMAT, cases, inspect
from scripts.audit_spora_generative_ui_revision import replay
from scripts.audit_spora_ui_choice import probes, routing_probes, state_probes


def button(label='确认归档', action='确认归档', intent='archive'):
    return json.dumps({
        'format': FORMAT,
        'root': {'id': 'choice', 'type': 'button', 'props': {'label': label},
                 'actions': [{'id': 'choice-action', 'kind': 'submit', 'label': action,
                              'payload': {'intent': intent}}]},
    })


class ButtonAuditTests(unittest.TestCase):
    def test_routing_balances_questions_and_rotates_all_positions(self):
        rows = list(routing_probes())
        self.assertEqual(len(rows), 36)
        self.assertEqual(sum(row['expected'] == '文字' for row in rows), 18)
        for case in {row['case'] for row in rows}:
            group = [row for row in rows if row['case'] == case]
            self.assertEqual(len({row['prompt'].splitlines()[-1] for row in group}), 1)
            self.assertEqual(len({row['expected'] for row in group}), 1)
            self.assertEqual({row['choices'].index(row['expected']) for row in group}, {0, 1, 2})

    def test_exact_label_and_code_are_independently_required(self):
        self.assertTrue(inspect(button(), '确认归档', 'archive')['joint_match'])
        for field, change in [('button_match', {'label': '不确认归档'}),
                              ('action_match', {'action': '取消'}),
                              ('intent_match', {'intent': 'cancel'})]:
            with self.subTest(field=field):
                row = inspect(button(**change), '确认归档', 'archive')
                self.assertTrue(row['protocol_valid'])
                self.assertFalse(row[field])
                self.assertFalse(row['joint_match'])

    def test_invalid_output_cannot_pass(self):
        for raw in ('{', '{}', 'null'):
            row = inspect(raw, '确认归档', 'archive')
            self.assertFalse(row['protocol_valid'])
            self.assertFalse(row['joint_match'])

    def test_both_directions_and_both_catalog_orders(self):
        rows = list(cases())
        self.assertEqual(len({row['case'] for row in rows}), 16)
        for row in rows:
            self.assertEqual(list(row['catalog'].items())[row['target_position'] - 1],
                             (row['expected'], row['expected_intent']))
            self.assertIn(json.dumps(row['catalog'], ensure_ascii=False), row['prompt'])
            peers = [r for r in rows if r['group'] == row['group']]
            self.assertEqual({(r['expected'], r['target_position']) for r in peers},
                             {(label, pos) for label in row['catalog'] for pos in (1, 2)})


class RevisionAuditTests(unittest.TestCase):
    case = next(c for c in cases() if c['case'] == 'continue-continue-1')
    first = {'raw': button('继续', '继续', 'continue'), 'ended_with_eos': True}

    def test_bad_first_button_never_generates_a_click(self):
        first = {**self.first, 'raw': button('继续', '继续', 'pause'), 'joint_match': True}
        row = replay(self.case, first, accepted=True, decode=self.fail)
        self.assertEqual(row['blocked_at'], 'initial')
        self.assertNotIn('events', row)
        self.assertEqual(len(list(probes({'rows': [row]}))), 32)

    def test_action_outcome_changes_expected_revision(self):
        for accepted, label, code in [(True, '暂停', 'pause'), (False, '继续', 'continue')]:
            def decode(text, catalog):
                self.assertIn(json.dumps({'running': accepted})[1:-1], text)
                return button(label, label, code), 80, 1.0, True

            row = replay(self.case, self.first, accepted=accepted, decode=decode)
            self.assertTrue(row['revised'])
            self.assertEqual(row['final_render'], f'[{label}]')
            self.assertEqual([e['kind'] for e in row['events']],
                             ['ui.generated', 'ui.rendered', 'ui.action', 'ui.generated', 'ui.rendered'])

    def test_stale_text_cannot_be_published_as_a_successful_switch(self):
        row = replay(self.case, self.first, accepted=True,
                     decode=lambda *_: (button('继续', '暂停', 'pause'), 80, 1.0, True))
        self.assertEqual(row['blocked_at'], 'revision')
        self.assertEqual(row['events'][-1]['kind'], 'ui.action')
        self.assertNotIn('final_render', row)

    def test_history_control_changes_only_the_prefix(self):
        rows = list(state_probes())
        self.assertEqual(len(rows), 16)
        for current, history in zip(rows[::2], rows[1::2]):
            self.assertEqual(history['prompt'].split('\n', 1)[1], current['prompt'])
            self.assertEqual(history['expected'], current['expected'])
