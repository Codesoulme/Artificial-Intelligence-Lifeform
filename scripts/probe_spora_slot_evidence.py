"""Fixed questions with six evidence assignments per record, using the archived role head."""
import argparse
from itertools import permutations
from pathlib import Path

from scripts import probe_spora_role_slots as slots

torch, read, save, sha = slots.torch, slots.read, slots.save, slots.sha
SOURCE = slots.ROOT/'runs/research/spora-role-slots-v1-20261215-retry7'
PIN = 'f13616576fe2bf81a481e8bb991bf86f16879b2d12d7e3a9d4a544fb7f4e8929'
ITEMS = ('雨伞', '相机', '书签', '围巾')
ROLES = ('交出者', '接收者', '保管者')
ORDERS = tuple(permutations(range(3)))


def cases():
    for mode in ('names', 'relative'):
        for item in ITEMS:
            questions = (f'谁是{item}的交出者？', f'谁是{item}的接收者？', f'谁保管了{item}？')
            for names in ('甲乙', '乙甲'):
                values = (*names, '未注明') if mode == 'names' else ('前者', '后者', '未注明')
                prefix = f'陈述：{names[0]}和{names[1]}核对了{item}的交接记录。'
                for q, question in enumerate(questions):
                    for order in ORDERS:
                        facts = '，'.join(f'{role}：{values[j]}' for role, j in zip(ROLES, order, strict=True))
                        label = 2 if order[q] == 2 else '甲乙'.index(names[order[q]])
                        yield mode, q, prefix+facts+'。问题：'+question, label


def verify_positions(tokenizer, texts):
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        for pos in slots.markers(text, tokenizer):
            index = slots.token_marker(encoded.input_ids, pos, tokenizer, text)
            matches = [i for i, (start, end) in enumerate(encoded.offset_mapping) if start <= pos < end]
            if not matches or matches[-1] != index or encoded.offset_mapping[index][1] != pos+1:
                raise ValueError('Prefix marker does not end at the expected token')


def frozen():
    saved, manifest = read(SOURCE/'result.json'), read(SOURCE/'manifest.json')
    if (sha(SOURCE/'result.json') != PIN or sha(SOURCE/'manifest.json') != saved['manifest']
            or manifest['plan'] != slots.plan() or sha(SOURCE/'features.pt') != manifest['features']):
        raise ValueError('Changed slot history')
    features = torch.load(SOURCE/'features.pt', map_location='cpu', weights_only=True)
    old = slots.rows()
    if (list(features) != [r['text'] for r in old]
            or dict(slots.evaluate(SOURCE, old, features), manifest=saved['manifest']) != saved):
        raise ValueError('Changed frozen scores')
    train = [r for r in old if r['split'] == 'train']
    head = slots.study.fit(torch.stack([features[r['text']] for r in train]), [r['label'] for r in train])
    if slots.digest(head.numpy().tobytes()) != saved['weights']:
        raise ValueError('Different head')
    return features, head


def metrics(truth, pred):
    if truth.shape != pred.shape or truth.ndim != 2 or truth.size(1) != 6 or not ((0 <= pred) & (pred <= 2)).all():
        raise ValueError('Expected complete groups of six')
    if not (truth.sort(1).values == torch.tensor([0, 0, 1, 1, 2, 2])).all():
        raise ValueError('Unbalanced assignments')
    correct = truth == pred
    return dict(total=truth.numel(), correct=int(correct.sum()), known=int((correct & (truth != 2)).sum()),
                wrong_name=int((~correct & (truth != 2) & (pred != 2)).sum()),
                missed=int(((truth != 2) & (pred == 2)).sum()),
                invented=int(((truth == 2) & (pred != 2)).sum()),
                groups=len(truth), complete=int(correct.all(1).sum()),
                unchanged=int((pred == pred[:, :1]).all(1).sum()),
                sufficiency=int(((truth == 2) == (pred == 2)).all(1).sum()),
                known_group=int((correct | (truth == 2)).all(1).sum()),
                confusion=torch.bincount((3*truth+pred).flatten(), minlength=9).reshape(3, 3).tolist())


def evaluate(rows, features, head):
    views = torch.stack([features[text] for _, _, text, _ in rows])
    pred = slots.study.predict(views, head).reshape(-1, 6)
    truth = torch.tensor([label for _, _, _, label in rows]).reshape(-1, 6)
    modes = [r[0] for r in rows[::6]]
    questions = torch.tensor([r[1] for r in rows[::6]])
    prefix = views[:, :3].reshape(len(pred), 6, -1)
    result = dict(all=metrics(truth, pred), question_only=metrics(truth, questions[:, None].expand_as(pred)),
                  constant_prefix=int((prefix == prefix[:, :1]).all(2).all(1).sum()))
    for mode in ('names', 'relative'):
        mask = torch.tensor([m == mode for m in modes])
        result[mode] = metrics(truth[mask], pred[mask])
    for i, role in enumerate(ROLES):
        result[role] = metrics(truth[questions == i], pred[questions == i])
    return dict(pred=pred.tolist(), labels=truth.tolist(), summary=result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--encode', metavar='PLAN_SHA')
    mode.add_argument('--score', metavar='MANIFEST_SHA')
    mode.add_argument('--verify', metavar='RESULT_SHA')
    args = cli.parse_args()
    torch.set_num_threads(2)
    old, head = frozen()
    rows = list(cases())
    texts = [r[2] for r in rows]
    if len(set(texts)) != len(texts) or set(old).intersection(texts):
        raise ValueError('Duplicate input')
    checks = list(old)[::34]
    tokenizer = slots.prior.review.audit.tokenizer()
    verify_positions(tokenizer, [*old, *texts])
    sources = [Path(__file__), *(slots.loader.MODEL/name for name in ('tokenizer.json', 'tokenizer_config.json'))]
    protocol = dict(parent=PIN, files={p.name: slots.digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in sources},
                    data=slots.digest(repr(rows).encode()), count=len(rows), controls=len(checks), cap_mib=2200)
    root = args.root
    plan, folder, output = root/'plan.json', root/'capture', root/'result.json'
    if args.prepare:
        root.mkdir(exist_ok=False)
        save(plan, protocol)
        print(sha(plan), protocol)
        return
    if read(plan) != protocol:
        raise ValueError('Changed protocol')
    manifest = folder/'manifest.json'
    if args.encode:
        if args.encode != sha(plan) or folder.exists():
            raise ValueError('Invalid plan or occupied capture')
        slots.encode(folder, checks+texts)
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Changed result')
    expected = read(output)['manifest'] if args.verify else args.score
    meta = read(manifest)
    if (sha(manifest) != expected or meta['plan'] != slots.plan() or sha(folder/'features.pt') != meta['features']
            or meta['peak'] > protocol['cap_mib']*1024**2 or meta['count'] != len(checks+texts)):
        raise ValueError('Invalid extraction')
    features = torch.load(folder/'features.pt', map_location='cpu', weights_only=True)
    if list(features) != checks+texts or any(not torch.equal(old[s], features[s]) for s in checks):
        raise ValueError('Historical controls or order changed')
    report = dict(plan=sha(plan), manifest=expected, synthetic=True, publishable=False, **evaluate(rows, features, head))
    if args.verify:
        if report != read(output):
            raise ValueError('Different scores')
    else:
        save(output, report)
    print(sha(output), report['summary'])


if __name__ == '__main__':
    main()
