"""Test sentence pooling on equivalent orders and changes of mind."""

import argparse
import json
from pathlib import Path
import re

import torch

from scripts import audit_spora_ui_modality_position as position


audit = position.audit
capture = position.capture


def sentences(question):
    parts = re.findall(r'[^。？！]+[。？！]?', question)
    if not parts or ''.join(parts) != question:
        raise ValueError('Malformed test sentence')
    return parts


def decisions(rows, lookup, head):
    w, b = head
    values = torch.stack([torch.stack([lookup[p] for p in sentences(r['question'])]).mean(0)
                          for r in rows])
    return [audit.decode(s) for s in values.double() @ w + b]


def corrections():
    choices = ('只用文字解释。', '只留可操作的按钮。', '需要说明和可操作的按钮。')
    return [dict(question=stem + choices[i] + '改主意了。' + choices[j], mode=capture.MODES[j])
            for stem in ('升序和降序。', '大数先排和小数先排。')
            for i in range(3) for j in range(3) if i != j]


def run(folder, verify):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    torch.set_num_threads(1)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    rows = capture.dataset()
    train = [r for r in rows if r['split'] == 'train']
    held = [r for r in rows if r['split'] != 'train']
    swapped = [position.reverse(r) for r in held]
    revised = corrections()
    parts = sorted({s for r in rows + swapped + revised for s in sentences(r['question'])})
    path = folder / 'sentences.pt'
    if not verify:
        folder.mkdir(parents=True, exist_ok=False)
        vectors = audit.pooling.extract([dict(question=q) for q in parts])['weighted']
        torch.save(dict(sentences=parts, vectors=vectors), path)
    data = torch.load(path, weights_only=True, map_location='cpu')
    vectors = data['vectors']
    if (data['sentences'] != parts or vectors.shape != (len(parts), 1536)
            or not torch.isfinite(vectors).all()):
        raise ValueError('Unexpected sentence features')
    lookup = dict(zip(parts, vectors.double(), strict=True))
    x = torch.stack([torch.stack([lookup[p] for p in sentences(r['question'])]).mean(0) for r in train])
    head = audit.train(train, x, 'joint')
    before = decisions(held, lookup, head)
    after = decisions(swapped, lookup, head)
    changed = decisions(revised, lookup, head)
    results = dict(
        matches=sum(p == r['mode'] for p, r in zip(before, held, strict=True)),
        matches_front=sum(p == r['mode'] for p, r in zip(after, held, strict=True)),
        stable=sum(a == b == r['mode'] for a, b, r in zip(before, after, held, strict=True)),
        revised=sum(p == r['mode'] for p, r in zip(changed, revised, strict=True)),
    )
    report = dict(format='spora-ui-sentence-modes-v1', synthetic=True, results=results,
                  base=WEIGHT_SHA, features=position.digest(path),
                  cases=audit.pilot.fingerprint(rows + swapped + revised),
                  inputs={Path(m).name: position.digest(Path(m)) for m in
                          (__file__, position.__file__, audit.__file__, capture.__file__, audit.pooling.__file__)},
                  before=before, after=after, changed=changed)
    result = folder / 'result.json'
    if verify:
        if json.loads(result.read_bytes()) != report:
            raise ValueError('Sentence replay mismatch')
    else:
        result.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.verify)
