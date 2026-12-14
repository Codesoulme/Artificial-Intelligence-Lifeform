"""Compare independent reviewed corrections with joint fitting on frozen and fresh role probes."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_role_influence as prior
from scripts import deepseek_spora_full_stream_loader as loader
from spora import research_independent_roles as separate
from spora.event_ledger import digest, canonical

probe = prior.probe
torch, review, roles = probe.torch, probe.review, probe.roles
read, save, sha = probe.read, probe.save, probe.file_sha256
DATA = ROOT/'data/spora-independent-roles-v1.json'
ARMS = ('parent', 'nearest', 'local', 'single', 'blend')


def plan():
    old = prior.SOURCE/'result.json'
    if sha(old) != prior.PIN:
        raise ValueError('Unrecognized historical run')
    for name, expected in read(old)['sources'].items():
        path = next(d/name for d in (ROOT/'scripts', ROOT/'spora') if (d/name).is_file())
        if digest(path.read_bytes().replace(b'\r\n', b'\n')) != expected:
            raise ValueError('Changed historical protocol: '+name)
    paths = [Path(__file__), Path(separate.__file__), DATA, Path(loader.__file__), Path(prior.__file__),
             *(loader.MODEL/n for n in ('config.json', 'tokenizer.json', 'tokenizer_config.json'))]
    return dict(source=prior.PIN, model=loader.WEIGHT_SHA, layer=probe.source.dev.LAYER,
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths})


def cases(params):
    data = read(DATA)
    if list(data) != ['first', 'second']:
        raise ValueError('Expected two distinct batches')
    used = set(params[2]) | {t for group in probe.source.dev.HEADERS for t in group}
    for rows in read(probe.source.DATA).values():
        for _, _, _, _, parts, _, _ in probe.source.examples(rows):
            used.update(p.masked for p in parts)
    for group, triples in data.items():
        if len(triples) != 8:
            raise ValueError('Need eight contrasts per batch')
        for triple in triples:
            if len(triple) != 3:
                raise ValueError('Expected first, second, unresolved')
            for label, text in enumerate(triple):
                if (text in used or text.count('甲') != 1 or text.count('乙') != 1
                        or text.index('甲') >= text.index('乙')):
                    raise ValueError('Duplicate or invalid frame: '+text)
                used.add(text)
                yield group, text, label


def encode(root, binding, params, examples, rows):
    free, total = torch.cuda.mem_get_info()
    cap = 2200*1024**2
    if free < cap + 384*1024**2:
        raise MemoryError('Insufficient free VRAM for frozen prefix')
    torch.cuda.set_per_process_memory_fraction(cap/total)
    depth = binding['layer'] + 1  # capture the requested layer before the final normalization
    count = read(loader.MODEL/'config.json')['num_hidden_layers']
    model = loader.load_full_streamed(skip_replaced=tuple(range(depth, count)), stage_output_projection=True)
    del model.model.layers[depth:]
    model.lm_head = torch.nn.Identity()
    if any(p.is_meta for p in model.parameters()):
        raise ValueError('Incomplete prefix')
    chat = SimpleNamespace(tokenizer=review.audit.tokenizer(), base=model)
    for _, frame, _, _ in examples:
        if not torch.equal(probe.source.dev.feature(chat, frame), params[2][frame]):
            raise ValueError('Prefix failed to reproduce earlier features')
    print('Historical features identical:', len(examples), flush=True)
    words = {text: probe.source.dev.feature(chat, text) for _, text, _ in rows}
    if binding != plan() or sha(loader.MODEL/'model.safetensors') != binding['model']:
        raise ValueError('Inputs changed during extraction')
    root.mkdir(exist_ok=False)
    torch.save(words, root/'features.pt')
    save(root/'features.json', dict(plan=binding, features=sha(root/'features.pt'),
                                    peak=torch.cuda.max_memory_allocated(), checked=len(examples)))
    print(sha(root/'features.json'), 'features', len(words), 'peak', torch.cuda.max_memory_allocated())


def history(tok):
    # Prefixes are retrospective test cases, not current grants. Replay using the feedback visible then.
    manifest = read(prior.SOURCE/'result.json')['manifest']
    public = review.audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(manifest['public']))
    for name in ('full', 'unrelated', 'changed', 'empty'):
        pins = review.Heads(**manifest['snapshots'][name])
        service = review.Review(prior.SOURCE/name/'isolated.jsonl', tok, public)
        verified = service._read(pins)
        if name in ('unrelated', 'changed'):
            yield name, roles.support(verified)
            continue
        state = review._Projection(service.journal, tok, pins, public)
        if name == 'full':
            yield 'pending', roles.support(state)
        for n, event in enumerate(review._events(service.path), 1):
            state.apply(event['payload'])
            if name == 'full':
                yield f'add{n}', roles.support(state)
            elif n >= 13:
                yield ('renewed' if n == 13 else f'drop{n-13}'), roles.support(state)
        if state.head != pins.decision or state.active() != verified.active():
            raise ValueError('Historical replay mismatch')


def metrics(labels, pred, parent):
    rows = list(zip(labels, pred, parent, strict=True))
    return dict(correct=sum(y == a for y, a, _ in rows), gained=sum(a == y != p for y, a, p in rows),
                lost=sum(p == y != a for y, a, p in rows), missed=sum(a == 2 != y for y, a, _ in rows),
                wrong=sum(y != 2 and a != 2 and a != y for y, a, _ in rows),
                invented=sum(y == 2 != a for y, a, _ in rows),
                triples=sum(labels[i:i+3] == pred[i:i+3] for i in range(0, len(labels), 3))
                if labels == [0, 1, 2]*8 else None)


def signature(model):
    return {frame: probe.fingerprint([identity, *(digest(t.numpy().tobytes()) for t in (bank.keys, bank.values))])
            for frame, (identity, bank) in model.units.items()}


def compare(params, examples, old, rows, features):
    tests = [(g, features[s], y) for g, s, y in rows] + [('old', x, y) for _, x, y in old]
    tests.extend(('anchors', x, i//10) for i, x in enumerate(params[1]))
    replay = separate.IndependentRoles(*params)
    steps = []
    for name, support in history(review.audit.tokenizer()):
        before = replay.units
        replay.refresh(support)
        retained = [k for k in replay.units if k in before and before[k][0] == replay.units[k][0]]
        if any(replay.units[k] is not before[k] for k in retained):
            raise ValueError('Unrelated parameter rebuilt')
        cold = separate.IndependentRoles(*params)
        cold.refresh(dict(reversed(list(support.items()))))
        if signature(cold) != signature(replay):
            raise ValueError('Independent fit drifted after restart')
        joint = roles.LocalRoles(*params, support)
        records = {}
        active = [('seen', params[2][frame], label) for frame, (label, _) in support.items()]
        for group, x, label in tests + active:
            shared, individual = joint.read(x), replay.read(x)
            if individual['selected'] != shared['nearest_key'] or individual != cold.read(x):
                raise ValueError('Different retrieval or restart')
            merged = dict(**shared, **individual)
            records.setdefault(group, []).append((label, merged))
        results = {}
        for group, records_for_group in records.items():
            labels = [y for y, _ in records_for_group]
            pred = {arm: [p[arm] for _, p in records_for_group] for arm in ARMS}
            if group == 'anchors' and any(v != pred['parent'] for v in pred.values()):
                raise ValueError('Anchor drift')
            results[group] = dict(predictions=pred, scores={a: metrics(labels, v, pred['parent'])
                                                           for a, v in pred.items()})
        steps.append(dict(name=name, units=signature(replay), retained=len(retained), results=results))
    if len(steps) != 28 or steps[0]['results'] != steps[-1]['results'] or steps[-1]['units']:
        raise ValueError('Incomplete rollback')
    full, unrelated, changed, renewed = steps[12:16]
    if (full['results'] != renewed['results'] or full['units'] == renewed['units']
            or unrelated['units'] != full['units'] or changed['retained'] != 11 or renewed['retained'] != 11):
        raise ValueError('Dependency refresh failed')
    prior_steps = read(prior.SOURCE/'result.json')['steps']
    for idx, phase in ((0, 'pending'), (6, 'half'), (12, 'full'), (14, 'changed'), (21, 'revoked'), (27, 'empty')):
        if steps[idx]['results']['old']['predictions']['local'] != prior_steps[phase]['predictions']:
            raise ValueError('Earlier joint reference changed')
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--encode', action='store_true')
    mode.add_argument('--evaluate', metavar='FEATURE_MANIFEST_SHA256')
    mode.add_argument('--verify', metavar='RESULT_SHA256')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.root
    binding = plan()
    params, examples, old = probe.inputs()
    rows = list(cases(params))
    if args.encode:
        return encode(root, binding, params, examples, rows)
    result = root/'result.json'
    if args.verify and sha(result) != args.verify:
        raise ValueError('Changed result')
    pin = args.evaluate or read(result)['manifest']
    meta = read(root/'features.json')
    if sha(root/'features.json') != pin or meta['plan'] != binding or sha(root/'features.pt') != meta['features']:
        raise ValueError('Feature binding changed')
    features = torch.load(root/'features.pt', map_location='cpu', weights_only=True)
    if list(features) != [s for _, s, _ in rows]:
        raise ValueError('Different feature rows')
    steps = compare(params, examples, old, rows, features)
    report = dict(manifest=pin, synthetic=True, publishable=False, steps=steps)
    if args.verify:
        if canonical(report) != canonical(read(result)):
            raise ValueError('Replay mismatch')
    else:
        save(result, report)
    print(sha(result), 'states', len(steps))
    for key, obj in steps[12]['results'].items():
        print(key, {a: s['correct'] for a, s in obj['scores'].items()})


if __name__ == '__main__':
    main()
