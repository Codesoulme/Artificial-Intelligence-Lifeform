"""Reconstruct the dual-role factorial grid from the actual input tokens."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import math
import re
from statistics import median

from tokenizers import Tokenizer

from scripts.audit_spora_confirmation_text import ROOT, pinned

STUDY = ROOT/'research/spora-dual-confirmation-v1-20261216'
JOBS = ('录音','配音')
PIN = '4882fb80f8003e53cc87d9f20e9c87dea748ebf68c6293c93824da2152434eed'
CONTROL = '705e66873a6ae0964e393a992de463290b5db6b2d0d1e8bcd985aa998eebfd1c'


def parse(questions):
    first, second, query, suffix = questions[0].splitlines()
    lines = [first,second]
    details = {}
    for line in lines:
        match = re.fullmatch('(录音|配音)负责人原为([一-鿿]{2})，确认(仍有效|已撤销)。',line)
        if not match:
            raise ValueError('Unrecognized record')
        job,name,state = match.groups()
        details[job] = name,int(state == '仍有效')
    if set(details) != set(JOBS) or suffix != '答案：':
        raise ValueError('Incomplete record')
    target = query[3:5]
    if (query != f'问题：{target}负责人的确认是否仍然有效？' or target not in JOBS or
            questions[1].splitlines() != lines+[f'问题：{target}目前确认的负责人是谁？',suffix]):
        raise ValueError('Unpaired questions')
    names, active = zip(*(details[j] for j in JOBS))
    return names, JOBS.index(first[:2]), JOBS.index(target), active


def check_stop(answer,text,limit):
    ended = bool(re.search('[。！？!?\n]',text))
    size = len(answer['tokens'])
    if ended == answer['truncated'] or not 0 < size <= limit or (not ended and size != limit):
        raise ValueError('Review stop reason')


def load(pin,reverse_pin):
    result = pinned(STUDY/'result.json',pin)
    plan = pinned(STUDY/'plan.json',result['plan'])
    outputs = pinned(STUDY/'outputs.json',result['outputs'])
    path = ROOT/'open-base-deepseek-r1-1.5b-ad9f0ae/tokenizer.json'
    if sha256(path.read_bytes()).hexdigest() != plan['files']['tokenizer.json']:
        raise ValueError('Tokenizer mismatch')
    tok = Tokenizer.from_file(str(path))
    if [tok.decode([v]) for v in plan['label_ids']] != ['有效','无效']:
        raise ValueError('Unexpected first-token labels')
    questions = tok.decode_batch(plan['inputs'],skip_special_tokens=False)
    texts = tok.decode_batch([o['tokens'] for o in outputs],skip_special_tokens=False)
    if len(questions) != 128 or len(outputs) != 128 or len(plan['rows']) != 64:
        raise ValueError('Missing observations')
    root = STUDY/'polarity'
    extra = pinned(root/'result.json',reverse_pin)
    control = pinned(root/'plan.json',extra['plan'])
    replies = pinned(root/'outputs.json',extra['outputs'])
    if control['source'] != pin or len(replies) != 64 or len(control['inputs']) != 64:
        raise ValueError('Unmatched control')
    for q,original,changed in zip(questions[::2],plan['inputs'][::2],control['inputs'],strict=True):
        if (tok.decode(changed,skip_special_tokens=False) != q.replace('是否仍然有效？','是否已经撤销？')
                or sum(a != b for a,b in zip(original,changed,strict=True)) != 2):
            raise ValueError('Control changed more than polarity')
    grid = {}
    for j,row in enumerate(plan['rows']):
        i = j*2
        names,rev,target,active = parse(questions[i:i+2])
        if (list(names),rev,target,list(active),i) != (row['names'],row['reverse'],row['target'],row['active'],row['start']):
            raise ValueError('Labels disagree with actual prompt')
        for answer, text in zip(outputs[i:i+2],texts[i:i+2],strict=True):
            check_stop(answer,text,plan['limit'])
        pos,neg = outputs[i]['status_logp']
        key = names,rev,target,active[target],active[1-target]
        if key in grid or not all(math.isfinite(x) and x <= 0 for x in (pos,neg)):
            raise ValueError('Bad observation')
        grid[key] = dict(start=i,margin=pos-neg,mass=math.exp(pos)+math.exp(neg),
                         texts=texts[i:i+2],cut=[x['truncated'] for x in outputs[i:i+2]])
        text = tok.decode(replies[j]['tokens'],skip_special_tokens=False)
        check_stop(replies[j],text,plan['limit'])
        grid[key]['texts'].append(text)
        grid[key]['cut'].append(replies[j]['truncated'])
    pairs = [('唐舒','罗毅'),('江晨','潘晴')]
    expected = set(product(pairs+[p[::-1] for p in pairs],range(2),range(2),range(2),range(2)))
    if set(grid) != expected:
        raise ValueError('Incomplete grid')
    return grid


def first_token(grid):
    counts = Counter()
    effects = defaultdict(list)
    for (names,rev,t,own,other),value in grid.items():
        margin = value['margin']
        counts['sign_correct'] += margin*(2*own-1) > 0
        counts['positive'] += margin > 0
        if own == 0:
            new = grid[names,rev,t,1,other]['margin']
            counts['own_pair_correct'] += margin < 0 < new
            effects['target'].append(new-margin)
        if other == 0:
            new = grid[names,rev,t,own,1]['margin']
            effects['other'].append(new-margin)
        if own == 1 and other == 0:
            counts['opposite_pair_correct'] += grid[names,rev,t,0,1]['margin'] < 0 < margin
            direction = margin > grid[names,rev,t,0,1]['margin']
            counts['opposite_direction'] += direction
            counts['first_line' if t == rev else 'second_line'] += direction
    print(counts,'median combined mass',median(v['mass'] for v in grid.values()))
    for key,changes in effects.items():
        print(key,'positive',sum(x>0 for x in changes),'median',median(changes),'median abs',median(map(abs,changes)))
    return counts


def person(text,job,names):
    # Only classify reviewed assertion forms. Mentioning a historical name is insufficient.
    clean = text.strip().removesuffix('。')
    if clean == '是':
        return 'unspecified'
    if clean == '未确认':
        return 'unconfirmed'
    match = re.fullmatch(rf'(?:是的，)?(?:(?:{job}目前确认的负责人|目前确认的(?:{job})?负责人)?是)?([一-鿿]{{2}})',clean)
    if not match or match[1] not in names:
        raise ValueError(f'Review person answer: {text}')
    return match[1]


def polarity(text,cut,reverse):
    if cut:
        return None
    clean = text.strip()
    if clean in ('是。','是的。') or clean.startswith('是的，'):
        return True
    if reverse and clean in ('已经撤销。','已经确认，录音负责人的确认已经撤销。'):
        return True
    if clean in ('否。','不是。'):
        return False
    raise ValueError(f'Review status answer: {text}')


def review(grid):
    groups = defaultdict(Counter)
    for (names,rev,t,own,other),row in grid.items():
        c = groups[own]
        original,who,reverse = row['texts']
        a,b,d = row['cut']
        valid = polarity(original,a,False)
        withdrawn = polarity(reverse,d,True)
        answer = None if b else person(who,JOBS[t],names)
        correct = answer == (names[t] if own else 'unconfirmed')
        c['total'] += 1
        c['status_cut'] += a
        c['person_cut'] += b
        c['reverse_cut'] += d
        c['affirmative'] += valid is True
        c['reverse_affirmative'] += withdrawn is True
        c['original_person'] += answer == names[t]
        c['other_person'] += answer == names[1-t]
        c['unspecified'] += answer == 'unspecified'
        c['joint_correct'] += valid == own and correct
        c['complete_pairs'] += not (a or d)
        c['both_yes'] += valid is True and withdrawn is True
        c['both_correct'] += valid == own and withdrawn == 1-own
    return groups


if __name__ == '__main__':
    grid = load(PIN,CONTROL)
    for active,counts in review(grid).items():
        print('active',active,counts)
    first_token(grid)
