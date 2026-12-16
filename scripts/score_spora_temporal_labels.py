"""Score explicit current-state answers against the sealed source event branches."""
from collections import Counter
from hashlib import sha256
import re

from tokenizers import Tokenizer

from scripts import probe_spora_temporal_labels as probe
from scripts.score_spora_dual_confirmation import check_stop

PIN = '01cdca8b2f0135b38ed1c2790d43bb01616ae1464b747511fa5ab2d4db2a3362'


def classify(text,truncated,target):
    if truncated:
        return 'truncated'
    other = '配音' if target == '录音' else '录音'
    if other+'负责人' in text:
        return 'ambiguous_role'
    withdrawn = bool(re.search('撤回|撤销|无效|不成立',text))
    valid = bool(re.search('有效|已确认|已通过',text)) and not bool(re.search('未确认',text))
    if withdrawn and valid:
        return 'conflict'
    if withdrawn:
        return 'withdrawn'
    if valid:
        return 'active'
    if re.search('待定|未完成|未确认|尚未|状态|怎样|空',text):
        return 'unknown'
    return 'unclassified'


def load(pin):
    root = probe.STUDY
    result = probe.pinned(root/'result.json',pin)
    plan = probe.pinned(root/'plan.json',result['plan'])
    events = probe.pinned(root/'events.json',plan['events_sha256'])
    outputs = probe.pinned(root/'outputs.json',result['outputs'])
    path = probe.runner.loader.MODEL/'tokenizer.json'
    if sha256(path.read_bytes()).hexdigest() != plan['files']['tokenizer.json']:
        raise ValueError('Tokenizer changed')
    tok = Tokenizer.from_file(str(path))
    transformers = probe.base.audit.transformers
    hf_tokenizer = transformers.AutoTokenizer.from_pretrained(
        probe.runner.loader.MODEL,local_files_only=True)
    if probe.plan(root,hf_tokenizer) != plan:
        raise ValueError('Plan regeneration mismatch')
    rows = {}
    for meta,out in zip(plan['rows'],outputs,strict=True):
        prompt = tok.decode(meta['tokens'],skip_special_tokens=False)
        if not prompt.endswith(f"截至{probe.TIMES[1]}，{meta['target']}负责人的确认状态是什么？\n答案："):
            raise ValueError('Prompt and labels disagree')
        names,active = tuple(meta['names']),tuple(meta['active'])
        target = probe.JOBS.index(meta['target'])
        pair = probe.NAMES.index(names)
        state_index = ((0,1),(1,0)).index(active)
        log = events[pair][state_index]
        if (meta['receipt'] != log[-1]['event_hash']
                or log[-1]['event_id'] != ('undo0' if active == (0,1) else 'undo1')):
            raise ValueError('Receipt branch mismatch')
        decoded = tok.decode(out['tokens'],skip_special_tokens=False)
        check_stop(out,decoded,plan['limit'])
        text = decoded.strip()
        key = names,active,meta['target'],meta['view']
        if key in rows:
            raise ValueError('Duplicate condition')
        rows[key] = dict(text=text,truncated=out['truncated'],label=classify(text,out['truncated'],meta['target']))
    if len(rows) != 64:
        raise ValueError('Incomplete answers')
    return rows


def summarize(rows):
    result = {view:Counter() for view in ('snapshot','timeline','neutral_labels','temporal_labels')}
    for (names,active,target,view),answer in rows.items():
        category = answer['label']
        expected = 'active' if active[probe.JOBS.index(target)] else 'withdrawn'
        stats = result[view]
        stats['total'] += 1
        stats[category] += 1
        stats['correct'] += category == expected
        stats['incorrect'] += category in ('active','withdrawn') and category != expected
        stats[f'{expected}_n'] += 1
        stats[f'{expected}_correct'] += category == expected
    return result


if __name__ == '__main__':
    for view,counts in summarize(load(PIN)).items():
        print(view,counts)
