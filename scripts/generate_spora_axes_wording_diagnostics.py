"""Make two meaning-preserving wording changes near previously used anchors.

All records are synthetic diagnostic material; labels are not human-verified.
"""
import copy
import hashlib
import json
from pathlib import Path
import secrets
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = ROOT / 'runs/spora_evidence_axes_v2_20261126T213616Z_0a24d622/pilot-cases.json'
SELECTION = ROOT / 'runs/spora_axes_factor_diagnostics_20261126T214836Z_d38a4053/pilot-cases.json'
ENDINGS = {'accept': '这句话说的内容我同意。',
           'reject': '这句话的内容我不同意。',
           'query': '能说清这句话的意思吗？我还没决定是否赞同。',
           'unknown': '这句话我先不发表意见，也不提问。'}


def main():
    original_bytes, selected_bytes = ANCHORS.read_bytes(), SELECTION.read_bytes()
    originals = json.loads(original_bytes)['cases']
    chosen = {x['anchor_id'] for x in json.loads(selected_bytes)['cases']}
    anchors = [a for a in originals if a['id'] in chosen and a['split'] == 'train']
    if len(anchors) != 12 or len(chosen) != 12:
        raise ValueError('Expected twelve identifiable original training anchors')
    cases = []
    for anchor in anchors:
        if len(anchor['dialogue']) != 3 or anchor['attitude'] not in ENDINGS:
            raise ValueError('Unexpected anchor structure')
        for factor in ('opening', 'ending'):
            row = copy.deepcopy(anchor)
            if factor == 'opening':
                index = 0
                replacement = '先列出一句供讨论的话，列出来并不意味着同意：' + anchor['candidate']
            else:
                index = 2
                replacement = ENDINGS[anchor['attitude']]
            previous = row['dialogue'][index]['content']
            if previous == replacement:
                raise ValueError('Wording did not change')
            row['dialogue'][index]['content'] = replacement
            row['id'] = 'wording-' + hashlib.sha256((anchor['id'] + '|' + factor).encode()).hexdigest()[:24]
            row['anchor_id'], row['factor'] = anchor['id'], factor
            row.pop('pair_id', None)
            row.pop('attitude_pair_id', None)
            row['change'] = {'turn': index, 'before': previous, 'after': replacement,
                             'intended_effect': '保持来源、态度和类型的预期标签'}
            cases.append(row)
    run = ROOT / 'runs' / f"spora_axes_wording_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"
    run.mkdir(parents=True, exist_ok=False)
    data = (json.dumps({'cases': cases}, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    (run / 'cases.json').write_bytes(data)
    manifest = {'scope': 'Synthetic meaning-preserving rewrites of training anchors; requires independent semantic review.',
                'cases': len(cases), 'anchors_sha256': hashlib.sha256(original_bytes).hexdigest(),
                'selection_sha256': hashlib.sha256(selected_bytes).hexdigest(),
                'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'cases_sha256': hashlib.sha256(data).hexdigest(),
                'limitations': ['Wording edits are hand-authored, not verified by independent human annotators.',
                                'Each rewrite is restricted to a single turn, not a natural dialogue.',
                                'The anchors were used to train the assessed head.']}
    (run / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{run} cases={len(cases)}')


if __name__ == '__main__':
    main()
