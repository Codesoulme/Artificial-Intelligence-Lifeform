"""Replay rating choices through the existing Windows version-chat launcher."""

import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
from time import perf_counter

from scripts.train_spora_recurrent_counterfactual import store_json


ROOT = Path(__file__).resolve().parents[1]
FIRST = (
    ('/帮助', 'help', {}),
    ('/记 沈予安 | 饮品 | 果茶', 'saved', {'record': 1}),
    ('/评分 白榆旅馆 | 4.2', 'rating_observed', {'candidate': '白榆旅馆'}),
    ('/评分 青杏旅馆 | 4.3', 'rating_observed', {'candidate': '青杏旅馆'}),
    ('/评分 南湖旅馆 | 4.8', 'rating_observed', {'candidate': '南湖旅馆'}),
    ('/评分要求 必须 | 4.5', 'rating_requirement', {}),
    ('/选择候选 白榆旅馆', 'error', {}),
    ('/评估候选 白榆旅馆', 'rating_review', {'score': 4200, 'verdict': 'BLOCKED', 'exception': False}),
    ('这家评分低一点也行。', 'rating_proposal', {'candidate': '白榆旅馆'}),
    ('/确认例外 青杏旅馆', 'error', {}),
    ('/确认例外 白榆旅馆', 'rating_authorized', {'candidate': '白榆旅馆'}),
    ('/评估候选 白榆旅馆', 'rating_review', {'exception': True, 'threshold': 4500, 'strength': 'MANDATORY'}),
    ('/选择候选 青杏旅馆', 'error', {}),
    ('/选择候选 白榆旅馆', 'rating_selected', {'used_exception': True, 'repeated': False, 'tick': 6}),
    ('/选择候选 白榆旅馆', 'rating_selected', {'used_exception': True, 'repeated': True, 'tick': 6}),
    ('/例外 青杏旅馆', 'rating_proposal', {'candidate': '青杏旅馆'}),
)
SECOND = (
    ('/已选候选', 'rating_selected_status', {'candidate': '白榆旅馆', 'current': True, 'tick': 6}),
    ('/确认例外 青杏旅馆', 'error', {}),
    ('/评估候选 白榆旅馆', 'rating_review', {'exception': False, 'verdict': 'BLOCKED'}),
    ('/例外 青杏旅馆', 'rating_proposal', {'candidate': '青杏旅馆'}),
    ('/评分 青杏旅馆 | 未知', 'rating_observed', {}),
    ('/确认例外 青杏旅馆', 'error', {}),
    ('/选择候选 青杏旅馆', 'error', {}),
    ('/评估候选 青杏旅馆', 'rating_review', {'score': None, 'previous_score': 4300, 'verdict': 'NEEDS_EVIDENCE'}),
    ('/选择候选 南湖旅馆', 'rating_selected', {'candidate': '南湖旅馆', 'used_exception': False, 'tick': 8}),
    ('/选择候选 白榆旅馆', 'error', {}),
    ('/例外 白榆旅馆', 'rating_proposal', {}),
    ('/评分要求 最好 | 4.5', 'rating_requirement', {}),
    ('/确认例外 白榆旅馆', 'error', {}),
    ('/评估候选 白榆旅馆', 'rating_review', {'verdict': 'PREFERENCE_MISSED', 'exception': False}),
    ('/已选候选', 'rating_selected_status', {'candidate': '南湖旅馆', 'current': False, 'tick': 8}),
    ('请查沈予安的饮品当前版。', 'read', {'selected': [1]}),
    ('/评估候选 青杏旅馆', 'rating_review', {'score': None, 'previous_score': 4300}),
)


def run(profile, layers, cases):
    start = perf_counter()
    process = subprocess.run(
        ['cmd.exe', '/d', '/c', 'spora_version_chat.cmd', '--json', '--rating-choices',
         '--profile', str(profile), '--recurrent', *(str(layer) for layer in layers)],
        cwd=ROOT, input='\n'.join([*(line for line,_,_ in cases), '/退出', '']),
        encoding='utf-8', capture_output=True, timeout=260,
    )
    if process.returncode:
        raise RuntimeError(process.stderr)
    results = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    out = []
    for (line, kind, checks), result in zip(cases, results, strict=True):
        passed = result['kind'] == kind and all(result.get(key)==value for key,value in checks.items())
        if kind == 'help':
            passed = passed and '/确认例外' in result['answer']
        if kind == 'read':
            passed = passed and '果茶' in result['answer']
        out.append(dict(input=line, expected=kind, actual=result, passed=passed))
    return dict(checks=out, seconds=perf_counter()-start, passed=sum(item['passed'] for item in out))


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    profile = (args.output/'profile').resolve()
    first = run(profile,args.recurrent,FIRST)
    print('first',first['passed'],len(FIRST),flush=True)
    second = run(profile,args.recurrent,SECOND)
    print('restart',second['passed'],len(SECOND),flush=True)
    with sqlite3.connect(profile/'rating-choices.sqlite3') as connection:
        integrity = connection.execute('PRAGMA integrity_check').fetchone()[0]
        metadata = json.loads(connection.execute('SELECT metadata FROM rating_state').fetchone()[0])
    with sqlite3.connect(profile/'versions.sqlite3') as connection:
        version_count = connection.execute('SELECT COUNT(*) FROM versions').fetchone()[0]
    store_json(args.output/'result.json',
               dict(first=first,restart=second,integrity=integrity,metadata=metadata,version_count=version_count))
    if first['passed']!=len(FIRST) or second['passed']!=len(SECOND) or integrity!='ok' or version_count!=1:
        raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('recurrent',type=Path,nargs=3)
    main(parser.parse_args())
