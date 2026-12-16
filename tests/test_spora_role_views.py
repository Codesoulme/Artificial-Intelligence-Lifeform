import unittest

from scripts import probe_spora_role_views as probe


class Tokenizer:
    eos_token_id = 0

    def __len__(self):
        return 0x110000

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return ''.join(map(chr, tokens))


TOK = Tokenizer()


def read(text):
    _, roster, *jobs, question = text.splitlines()
    names = roster[3:-1].split('和')
    target = question.split('负责')[1].split('的人是')[0]
    values = dict(job[:-1].split('负责人：') for job in jobs)
    chosen = values.pop(target)
    truth = names[int(chosen[3])-1] if chosen.startswith('名单第') else chosen
    return truth, list(values.values())


class RoleViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = probe.prepare(TOK)
        cls.perfect = []
        for ids, endings in zip(cls.plan['inputs'], cls.plan['endings'], strict=True):
            truth, _ = read(TOK.decode(ids))
            logs = [[-1., -1.] if TOK.decode(end) == truth+'。' else [-2., -2.] for end in endings]
            cls.perfect.append(dict(logs=logs, tokens=TOK.encode(truth+'。')))

    def test_evidence_is_preserved_without_resolving_ordinal(self):
        for (key, texts, expected), indices in zip(probe.cases(), self.plan['mapping'], strict=True):
            for t, i, other in zip(texts, indices, ([key[0][key[-1]]], ['略'], []), strict=True):
                self.assertEqual(read(t), (expected, other))
                self.assertEqual(t, TOK.decode(self.plan['inputs'][i]))
                self.assertEqual('名单第' in t, key[1] == 'relative')
            self.assertEqual(texts[2].splitlines()[2], texts[0].splitlines()[2+key[4]])

    def test_ambiguous_and_missing_jobs(self):
        text = next(probe.cases())[1][0]
        for invalid in (text.replace('检录', '计时'), text.replace('负责计时', '负责录音'),
                        text.replace('负责人：', '岗位：'), text+'吗'):
            with self.assertRaises(ValueError):
                probe.views(invalid)

    def test_perfect_including_reused_rows(self):
        summary = probe.summarize(TOK, self.perfect, self.plan)
        for mode in probe.prior.MODES:
            for arm, count in zip(probe.ARMS, (192, 96, 48), strict=True):
                row = summary[f'{mode}_{arm}_all']
                self.assertEqual(row['unique'], count)
                self.assertEqual(row['correct'], 192)
                self.assertEqual(row['short_pairs'], 96)
                self.assertEqual(row['correct_four'], 48)
                self.assertEqual(row['conflict_correct'], 96)
                self.assertEqual(row['lost']+row['gained'], 0)

    def test_changes_are_counted_on_matching_records(self):
        rows = list(self.perfect)
        full, mask, selected = self.plan['mapping'][0]
        for i in (full, selected):
            rows[i] = dict(logs=[[-1., -1.]]*2, tokens=TOK.encode('唐？'))
        summary = probe.summarize(TOK, rows, self.plan)
        self.assertEqual(summary['direct_mask_all']['gained'], 1)
        selected = summary['direct_select_all']
        self.assertEqual(selected['lost'], 3)
        self.assertEqual(selected['tie'], 4)
        self.assertEqual(selected['short'], 188)
        self.assertEqual(summary['direct_full_other_first']['correct'], 96)

    def test_reject_missing_outputs_or_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            probe.summarize(TOK, self.perfect[:-1], self.plan)
        for x in (0., float('nan'), float('-inf')):
            with self.assertRaises(ValueError):
                probe.decision(TOK, '唐胡', dict(logs=[[x,-1.]]*2, tokens=[0]))


if __name__ == '__main__':
    unittest.main()
