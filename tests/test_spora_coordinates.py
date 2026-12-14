from itertools import permutations
import unittest

from scripts import audit_spora_coordinates as audit
from spora.research_address_coordinates import coordinate_signal
from spora.research_relation_admission import AdmissionTrace

try:
    import cn2an
except ModuleNotFoundError as exc:
    if exc.name != 'cn2an':
        raise
    cn2an = None


@unittest.skipUnless(cn2an, 'Requires requirements-spora-coordinate.txt')
class CoordinateTests(unittest.TestCase):
    def assert_both(self, a, b, expected):
        for x, y in permutations((a, b)):
            with self.subTest(left=x, right=y):
                self.assertEqual(coordinate_signal('residence', x, y), expected)

    def test_canonical_values_and_full_width(self):
        self.assert_both('一心路十九号楼一单元', '一心路１９号楼1单元', 'alias')
        self.assert_both('北山苑１２栋１０１室', '北山苑十二栋一百零一室', 'alias')
        self.assert_both('万松里八号', '万松里十八号', 'change')

    def test_coordinate_round_trip_and_nearby_identifiers(self):
        for n in (1, 2, 9, 10, 11, 12, 20, 99, 101, 110, 301, 450, 999, 1001, 2026):
            for unit in ('楼', '栋', '单元', '号', '号楼', '幢', '室', '组', '层'):
                text = '中山街' + cn2an.an2cn(n) + unit
                self.assert_both(text, f'中山街{n}{unit}', 'alias')
                self.assert_both(text, f'中山街{n + 1}{unit}', 'change')
                self.assert_both(text, f'中山街0{n}{unit}', 'uncertain')

    def test_deeper_detail_does_not_imply_change(self):
        self.assert_both('中山街', '中山街1号', 'uncertain')
        self.assert_both('渔港里六幢', '渔港里6幢2单元', 'uncertain')
        self.assert_both('渔港里六幢', '渔港里5幢2单元', 'change')
        self.assert_both('华林街四栋2单元', '华林街4栋3单元2楼', 'change')

    def test_no_unit_guess_or_silent_code_collapse(self):
        for a, b in [('01号', '1号'), ('〇三室', '3室'), ('3楼', '3栋'), ('一二层', '12层'),
                     ('4层2栋', '5层2栋'), ('3号4号', '3号5号'), ('1单元', '1层')]:
            self.assert_both('香河苑' + a, '香河苑' + b, 'uncertain')

    def test_no_place_name_or_job_rewriting(self):
        self.assert_both('三塘路6号', '3塘路6号', None)
        self.assert_both('十堰镇', '一堰镇', None)
        self.assert_both('一号桥西巷', '二号桥西巷', None)
        self.assert_both('滨江路3号', '沿江路3号', None)
        self.assertIsNone(coordinate_signal('occupation', '三号', '3号'))

    def test_unmodified_sources_survive_replay(self):
        old, new = '河口路五号', '河口路５号'
        trace = audit.observe('residence', old, new, coordinate_signal('residence', old, new))
        opened = AdmissionTrace.replay(trace.ledger.ledger_events)
        self.assertEqual(opened.current(audit.replay.NAME, 'residence').value, old)
        self.assertEqual(opened.pending['proposal'][2], new)
        self.assertEqual(opened.receipts['report'][0]['source'], 'document')

    def test_screen_cannot_pass_on_deferral_alone(self):
        rows = [dict(group=group, label=label, distance='deferred', prototype='uncertain', combined='uncertain')
                for group, _, _, label in audit.read(audit.DATA)['cases']]
        summary = audit.summarize(rows)
        self.assertFalse(summary['screen_pass'])
        self.assertEqual(summary['transfer']['combined']['write_correct'], 26)
        self.assertEqual(summary['transfer']['combined']['exact'], 10)
