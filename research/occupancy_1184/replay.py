"""Read-only playback of saved T1184 evidence. Uses only the standard library."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = 'birth rules eight repeat false_known false_unknown pending correct new continue'.split()
TITLES = '新建 学组合 学八址 复教 已知假消息 未知假消息 存下首票 重启后更正 未知真消息 继续学习'.split()
MODES = ('bitmap', 'forced', 'zero', 'reserved', 'table')


def playback(folder, seed, mode):
    def read(kind):
        path = folder / f'{seed}-{kind}.json'
        if kind == 'audit':
            return json.loads(path.read_bytes())
        return json.loads(gzip.decompress(path.with_suffix('.json.gz').read_bytes()))

    if any((p / 'STOP').exists() for p in (HERE, HERE.parent, HERE.parents[1], folder)):
        raise SystemExit('STOP')
    life, resume, audit = read('life'), read('resume'), read('audit')
    course, frames, proof = life['course'], life['traces'][mode], resume['proof'][mode]
    assert seed == course['seed'] == resume['seed'] == audit['seed']
    assert [x['step'] for x in frames] == STEPS
    assert proof['identical'] and proof['restored'] == frames[6]['snapshot']['sha256']
    assert proof['resumed'] == [x['snapshot']['sha256'] for x in frames[7:]]
    assert proof['full'] == proof['log_free'] and len(proof['full']) == 96
    assert [proof['full'][k] for k in course['keys']] == frames[6]['places']
    previous = None
    hashes, lines, votes = [], [], 0
    for i, x in enumerate(frames):
        snap = x['snapshot']
        body = snap['body']
        raw = json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        assert hashlib.sha256(raw).hexdigest() == snap['sha256']
        state = body['state']
        assert body['mode'] == mode and state['seed'] == seed
        assert len(state['places']) == 96 and len(x['places']) == len(course['keys']) == 10
        hashes.append(snap['sha256'])
        delta = ''
        if previous is not None:
            assert state['backbone'] == previous['backbone']
            changed = [k for k, pair in enumerate(zip(previous['places'], state['places'])) if pair[0] != pair[1]]
            gate = sum(a != b for a, b in zip(previous['gate'], state['gate'], strict=True))
            delta = f' 门变动 {gate} 项，地址行变动 {changed}'
        action = x['action'] or {}
        detail = ''
        if 4 <= i <= 8:
            key, value, replies = course['prompts'][[0, 1, 2, 2, 3][i-4]]
            old = frames[i-1]['places'][course['keys'].index(key)]
            assert (key, value, old) == (action['key'], action['candidate'], action['prior'])
            assert action['ask'] == (old != value)
            assert action['votes'] == ((replies[:1] if i == 6 else replies) if action['ask'] else [])
            if i != 6:
                votes += len(action['votes'])
            result = '待定' if i == 6 else ('写入' if action['accepted'] else '未写入')
            detail = f" 候选 {key}→{value}，票 {action['votes']}，{result}"
        previous = state
        lines.append(f"{i+1:02d} {TITLES[i]} {hashes[-1][:12]} 读出 {x['places']}{delta}{detail}")
    metrics = audit['life'][mode]
    assert votes == metrics['queries'] and metrics['resumed'] and metrics['no_log']
    print(f"\n只读回放 {seed} / {mode}，地址 {course['keys']}，-1 表示未知")
    print(*lines, sep='\n')
    print(f"断点和后续快照一致。核实 {votes} 票，审计报告显示组合保留 {metrics['retained']}/32，终局 {metrics['answers_final']}/10，误保留 {metrics['wrong_retained']}，漏写 {metrics['missed_truth']}。")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results', type=Path, default=HERE / 'results')
    cli.add_argument('--seed', type=int, choices=range(245000, 245004), default=245000)
    cli.add_argument('--mode', choices=MODES, default='bitmap')
    cli.add_argument('--all', action='store_true', help='show all 20 individuals')
    args = cli.parse_args()
    for seed in (range(245000, 245004) if args.all else [args.seed]):
        for mode in (MODES if args.all else [args.mode]):
            playback(args.results, seed, mode)
