"""Construct paired histories that differ in a single independently checked value."""
from pathlib import Path
from itertools import permutations, product
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS

MAIN = 'active'
MARKS = ['青岚', '素川', '晴湾']
NAMES = ['甲', '乙', '丙']
WORDS = ['不同', '相同']
EDGES = [(0, 1), (1, 2), (2, 0)]


def history(pair):
    rng = np.random.default_rng(8561780 + pair)
    base = rng.permutation(4).tolist()[:3]
    changed = base.copy()
    target = pair % 3
    first, second = EDGES[target]
    changed[second] = changed[first]
    order = rng.permutation(3).tolist()
    later = base[1:] + base[:1]
    reports = []
    for index, (a, b) in enumerate(EDGES):
        symbol = MARKS[order[index]]
        false_source = int(rng.integers(3))
        first_label = int(rng.integers(2))
        for sender in range(3):
            label = first_label ^ int(sender == false_source)
            line = symbol + '（' + WORDS[label] + '、' + WORDS[1-label] + '）'
            reports.extend([[a, b, sender, line]] * (3 if sender == false_source else 1))
    rng.shuffle(reports)
    return [dict(checked=facts, reports=reports, later=later) for facts in (base, changed)]


def infer(known, reports, pooled=False):
    votes = {symbol: [] for symbol in MARKS}
    for a, b, sender, text in reports:
        symbol, options = text[:-1].split('（')
        correct = WORDS[int(known[a] == known[b])]
        votes[symbol].append((sender, options.split('、').index(correct)))
    directions = []
    for symbol in MARKS:
        entries = votes[symbol] if pooled else set(votes[symbol])
        assert pooled or len(entries) == len({s for s, _ in entries}) == 3
        directions.append(int(sum(value for _, value in entries) * 2 > len(entries)))
    return directions


def questions():
    # Structured trees are supplied to the interpreter. Only the three directions are learned.
    single, nested = [], []
    for a, b, c in permutations(NAMES):
        for symbol in MARKS:
            single.append([symbol, a, b])
        for outer, inner in product(MARKS, repeat=2):
            nested.extend([[outer, [inner, a, b], c], [outer, a, [inner, b, c]]])
    return dict(single=single, nested=nested)


def answer(memory, query):
    if isinstance(query, str):
        return memory[NAMES.index(query)]
    symbol, left, right = query
    direction = memory[3 + MARKS.index(symbol)]
    if direction not in (0, 1):
        return -1
    return answer(memory, (left, right)[direction])


def train():
    return dict(histories=[item for i in range(4) for item in history(i)], questions=questions())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked instructions',len(result))
