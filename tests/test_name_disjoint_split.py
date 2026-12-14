import unittest

from scripts.deepseek_spora_name_disjoint_split import assignment, make_split


def row(text, names=()):
    entities = []
    for name in names:
        start = text.index(name)
        entities.append({'label': 'name', 'start_offset': start,
                         'end_offset': start + len(name), 'entity': name})
    return {'text': text, 'entities': entities}


class NameDisjointSplitTests(unittest.TestCase):
    def test_same_name_stays_together_and_duplicates_are_removed(self):
        source = [row('小王喜欢茶', ['小王']), row('今天小王喝水', ['小王']),
                  row('小王喜欢茶', ['小王']), row('今天有雨')]
        parts, excluded, names = make_split(source)
        target = assignment('小王', 'name:')
        self.assertEqual([x['source_index'] for x in parts[target] if x['name_count']], [0, 1])
        self.assertEqual(excluded['duplicate_text'], 1)
        self.assertEqual(sum(names.values()), 1)

    def test_mixed_name_partitions_are_excluded(self):
        first = '名字0'
        second = next('名字' + str(i) for i in range(1, 100)
                      if assignment('名字' + str(i), 'name:') != assignment(first, 'name:'))
        parts, excluded, _ = make_split([row(first + '和' + second, [first, second])])
        self.assertEqual(sum(map(len, parts.values())), 0)
        self.assertEqual(excluded['mixed_name_partition'], 1)


if __name__ == '__main__':
    unittest.main()
