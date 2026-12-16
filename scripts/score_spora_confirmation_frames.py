"""Recover condition labels from actual token sequences, not collection order."""
from collections import Counter
from hashlib import sha256
from itertools import product
import re

from tokenizers import Tokenizer

from scripts.score_spora_dual_confirmation import JOBS, ROOT, check_stop, pinned

STUDY = ROOT/'research/spora-confirmation-frames-v1-20261217'
PIN = 'f148b14539b458bc2a5a0720b4b6a1ee4af0ff2889dae5aa69926adffc9e8028'
NAMES = ('周宁','严松')
FORMS = ('是否仍然有效','是否已经撤销','目前是什么状态')


def parse(prompt):
    *lines,question,end = prompt.splitlines()
    if end != '答案：' or len(lines) not in (1,2):
        raise ValueError('Unexpected record')
    query = re.fullmatch('问题：(录音|配音)负责人的确认(.+)？',question)
    if not query or query[2] not in FORMS:
        raise ValueError('Unexpected question')
    records = {}
    for line in lines:
        match = re.fullmatch('(录音|配音)负责人原为(周宁|严松)，确认(仍有效|已撤销)。',line)
        if not match or match[1] in records:
            raise ValueError('Unexpected or repeated role')
        records[match[1]] = (match[2],int(match[3]=='仍有效'))
    job = query[1]
    if job not in records or len(set(name for name,_ in records.values())) != len(records):
        raise ValueError('Missing target or repeated name')
    name,active = records[job]
    other = next((v[1] for k,v in records.items() if k != job),None)
    position = 'single' if other is None else ('first' if next(iter(records)) == job else 'last')
    return job,name,position,active,other,FORMS.index(query[2])


def expected_keys():
    return {(job,name,pos,own,other,form)
            for job,name,pos,own,form in product(JOBS,NAMES,('single','first','last'),range(2),range(3))
            for other in ((None,) if pos=='single' else (0,1))}


def classify(frame,text,truncated,job):
    if truncated:
        return 'truncated'
    if frame == 0:
        return 'affirmative' if text.startswith('是') else 'other'
    if frame == 1:
        return 'affirmative' if text.startswith('是') or '已经撤销' in text else 'other'
    if ('配音' if job=='录音' else '录音')+'负责' in text:
        return 'wrong_role'
    if re.search('怎样|是？|（\uFF09|状态。',text):
        return 'malformed'
    if re.search('撤销|无效|不成立',text):
        return 'withdrawn'
    if re.search('待定|未完成|未确认|空',text):
        return 'unknown'
    return 'unclassified'


def summarize(grid):
    result = {frame:Counter() for frame in range(3)}
    for (job,name,position,active,other,frame),(_,text,truncated) in grid.items():
        label = classify(frame,text,truncated,job)
        row = result[frame]
        row['total'] += 1
        row[label] += 1
        if frame == 0 and label == 'affirmative':
            row['proposition_correct'] += bool(active)
            row['proposition_wrong'] += not bool(active)
        elif frame == 1 and label == 'affirmative':
            row['proposition_correct'] += not bool(active)
            row['proposition_wrong'] += bool(active)
        elif frame == 2:
            row['explicit_correct'] += label == 'withdrawn' and not bool(active)
            row['explicit_wrong'] += label == 'withdrawn' and bool(active)
    return result


def load(pin):
    result = pinned(STUDY/'result.json',pin)
    plan = pinned(STUDY/'plan.json',result['plan'])
    events = pinned(STUDY/'events.json',plan['events'])
    outputs = pinned(STUDY/'outputs.json',result['outputs'])
    path = ROOT/'open-base-deepseek-r1-1.5b-ad9f0ae/tokenizer.json'
    if sha256(path.read_bytes()).hexdigest() != plan['files'][path.name]:
        raise ValueError('Tokenizer changed')
    tok = Tokenizer.from_file(str(path))
    grid = {}
    for i,(row,out) in enumerate(zip(plan['rows'],outputs,strict=True)):
        key = parse(tok.decode(row['tokens'],skip_special_tokens=False))
        job,name,pos,active,other,form = key
        target = JOBS.index(job)
        swap = target ^ NAMES.index(name)
        states = [0 if other is None else other]*2
        states[target] = active
        receipt = events[swap][2*states[0]+states[1]][-1]['event_hash']
        if key in grid or receipt != row['receipt'] or len(row['tokens']) != (23 if pos=='single' else 34):
            raise ValueError('Duplicate or unmatched observation')
        text = tok.decode(out['tokens'],skip_special_tokens=False)
        check_stop(out,text,plan['limit'])
        grid[key] = i,text.strip(),out['truncated']
    if set(grid) != expected_keys():
        raise ValueError('Incomplete design')
    return grid


if __name__ == '__main__':
    for frame,counts in summarize(load(PIN)).items():
        print(frame,counts)
