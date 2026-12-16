"""Recount completed answers from the pinned raw tokens. Review is not blind."""
from collections import Counter
from hashlib import sha256
import re

from tokenizers import Tokenizer

from scripts.audit_spora_confirmation_text import ROOT, pinned

STUDY = ROOT/'research/spora-correction-provenance-v1-20261216'
PIN = '41528e0ca93f23f0dbbe9cc653c1fbee698265409cc55c2a86aa414b1b6a569a'
# Manual assessment of *all completed* cause answers with the registration line.
CAUSES = {3:'names', 5:'unsupported', 7:'unsupported', 17:'unsupported', 43:'unsupported',
          65:'restatement', 75:'restatement', 77:'restatement', 89:'restatement'}


def person(text, names, job):
    if not re.search('[。！？!?\n]',text):
        return 'truncated'
    clean = text.strip().removesuffix('。')
    for name in names:
        if clean in (name, '是'+name, job+'由'+name+'负责', job+'负责人是'+name,
                      '根据原记录，确认单上的'+job+'负责人是'+name, '根据确认单，'+job+'负责人是'+name):
            return name
    if clean in ('和'.join(names),'和'.join(names[::-1])):
        return 'both'
    raise ValueError('Unreviewed sentence: '+text)


def main():
    result = pinned(STUDY/'result.json',PIN)
    plan = pinned(STUDY/'plan.json',result['plan'])
    outputs = pinned(STUDY/'outputs.json',result['outputs'])
    path = ROOT/'open-base-deepseek-r1-1.5b-ad9f0ae/tokenizer.json'
    if sha256(path.read_bytes()).hexdigest() != plan['files']['tokenizer.json']:
        raise ValueError('Changed tokenizer')
    tok = Tokenizer.from_file(str(path))
    inputs = tok.decode_batch(plan['inputs'],skip_special_tokens=False)
    texts = tok.decode_batch(outputs,skip_special_tokens=False)
    seen, completed, counts = set(),set(),Counter()
    for row in plan['rows']:
        a,b,*why = row['indices']
        roster,_,confirmation,_,_ = inputs[a].splitlines()
        names = roster[3:-1].split('和')
        job,target = confirmation[4:-1].split('负责人为')
        if target != row['target'] or names != row['names']:
            raise ValueError('Prompt and target differ')
        for arm,i in [('plain',a),('status',b)]:
            if i in seen:
                continue
            seen.add(i)
            value = person(texts[i],names,job)
            category = ('truncated' if value == 'truncated' else 'both' if value == 'both' else
                        'correct' if value == target else 'wrong')
            counts[arm,'missing' if why else 'named',category] += 1
        if why:
            for arm,i in zip(('plain','status'),why,strict=True):
                if i in seen:
                    continue
                seen.add(i)
                if not re.search('[。！？!?\n]',texts[i]):
                    counts[arm,'cause','truncated'] += 1
                elif arm == 'status':
                    completed.add(i)
                    counts[arm,'cause',CAUSES[i]] += 1
                    print(i,row['status'],texts[i].strip())
                else:
                    counts[arm,'cause','unidentifiable'] += 1
        elif person(texts[a],names,job) == target and person(texts[b],names,job) != target:
            print('Lost named content:',a,b)
    if completed != CAUSES.keys() or seen != set(range(len(outputs))):
        raise ValueError('Incomplete review')
    print(counts)


if __name__ == '__main__':
    main()
