"""Frozen DeepSeek layer/position comparison with separate selection and evaluation."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_role_contrasts as previous
from spora import research_role_layers as study
from spora.event_ledger import digest

probe, torch, read, sha = previous.probe, previous.torch, previous.read, previous.sha
prior, save = probe.prior, probe.save
dev, loader = prior.probe.source.dev, prior.loader
DATA = ROOT/'data/spora-role-layers-v1.json'
SOURCE = ROOT/'runs/research/spora-role-subspace-v1-20261215'
CONTROL = study.KEYS.index('14:mean')


def plan():
    binding = probe.plan()
    if (sha(SOURCE/'result.json') != previous.PIN or
            sha(SOURCE/'extraction.json') != read(SOURCE/'result.json')['extraction'] or
            read(SOURCE/'extraction.json') != dict(plan=binding, features=sha(SOURCE/'features.json')) or
            sha(SOURCE/'features.pt') != read(SOURCE/'features.json')['features']):
        raise ValueError('Previous study changed')
    files = [DATA, Path(__file__), Path(study.__file__), Path(previous.__file__),
             Path(dev.__file__), Path(dev.owner.__file__)]
    return dict(source=previous.PIN, prior=binding, model=loader.WEIGHT_SHA,
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in files})


def inputs():
    params, examples, old = prior.probe.inputs()
    groups = dict(anchors=[(s, i) for i, group in enumerate(dev.HEADERS) for s in group],
                  seen=[(s, i) for _, s, _, i in examples])
    reference = dict(params[2])
    reference.update({s: v for (s, _), v in zip(groups['anchors'], params[1], strict=True)})
    texts = [p.masked for rows in read(prior.probe.source.DATA).values()
             for _, _, _, _, parts, _, _ in prior.probe.source.examples(rows) for p in parts]
    groups['history'] = [(s, y) for s, (_, _, y) in zip(texts, old, strict=True)]
    reference.update({s: v for s, (_, v, _) in zip(texts, old, strict=True)})
    for root, source in ((probe.run.SOURCE, prior), (probe.source.SOURCE, probe.run), (SOURCE, probe)):
        reference.update(torch.load(root/'features.pt', map_location='cpu', weights_only=True))
        groups['history'].extend((s, y) for g, s, y in source.cases(params) if g != 'cal')
    if len(groups['history']) != 296:
        raise ValueError('Changed regression population')
    used = set(reference)
    data = read(DATA)
    for name, count in [('train', 4), ('dev', 3), ('one', 4), ('two', 4)]:
        block = data[name]
        rows = list(study.crossed(block['frames'], block['topics']))
        if len(rows) != count * 48:
            raise ValueError('Wrong frame count')
        for text, _ in rows:
            if text in used:
                raise ValueError('Repeated prompt: '+text)
            used.add(text)
        groups[name] = rows
    return groups, reference, params[0]


@torch.inference_mode()
def encode(groups, reference):
    free, total = torch.cuda.mem_get_info()
    cap = 2500 * 1024**2
    if free < cap + 384 * 1024**2:
        raise MemoryError('Not enough free GPU memory for prefix')
    torch.cuda.set_per_process_memory_fraction(cap/total)
    depth = max(study.LAYERS) + 1
    count = read(loader.MODEL/'config.json')['num_hidden_layers']
    base = loader.load_full_streamed(skip_replaced=tuple(range(depth, count)), stage_embeddings=True)
    del base.model.layers[depth:]
    base.lm_head = torch.nn.Identity()
    if any(p.is_meta for p in base.parameters()):
        raise ValueError('Incomplete prefix')
    tok = prior.review.audit.tokenizer()
    suffix = tok.encode(study.SUFFIX, add_special_tokens=False)
    if tok.decode(suffix[:1]) != '\n':
        raise ValueError('Suffix boundary must be one token')

    def hidden(ids):
        embeds = base.model.embed_tokens(torch.tensor([ids])).to('cuda')
        return base.model(inputs_embeds=embeds, output_hidden_states=True, use_cache=False).hidden_states

    features = {}
    rounding = 0
    for group, rows in groups.items():
        for text, _ in rows:
            if text in features:
                continue
            ids = tok.encode(text, add_special_tokens=False)
            raw, extended = hidden(ids), hidden(ids+suffix)
            views = []
            for layer in study.LAYERS:
                x, tail = raw[layer][0].float(), extended[layer][0, len(ids):].float()
                views.extend((x.mean(0), x[-1], tail[0], tail[-1]))
            # Match the historical single-vector reduction order for a bitwise control.
            normalized = torch.nn.functional.normalize(torch.stack(views), dim=-1)
            single = torch.nn.functional.normalize(views[CONTROL], dim=0)
            if text in reference:
                rounding += int(not torch.equal(single, normalized[CONTROL]))
            normalized[CONTROL] = single
            features[text] = normalized.cpu()
            if text in reference and not torch.equal(features[text][CONTROL], reference[text]):
                error = (features[text][CONTROL] - reference[text]).abs().max().item()
                raise ValueError(f'Layer 14 control did not reproduce: {text} (max {error})')
        print(group, len(features), 'unique prompts; historical reduction differences', rounding, flush=True)
    return torch.stack(list(features.values()))


def evaluate(groups, features, parent):
    index = {s: i for i, s in enumerate(dict.fromkeys(s for rows in groups.values() for s, _ in rows))}
    if (features.shape != (len(index), len(study.KEYS), parent.size(0)) or
            not torch.isfinite(features).all()):
        raise ValueError('Invalid feature bank')

    def batch(rows):
        return features[[index[s] for s, _ in rows]], [y for _, y in rows]

    train, labels = batch(groups['anchors'] + groups['train'])
    weights = study.fit(train, labels)
    x, y = batch(groups['dev'])
    selection = {key: study.paired(y, (x[:, i] @ weights[i]).argmax(-1).tolist())
                 for i, key in enumerate(study.KEYS)}
    winner = study.select(selection)
    # Holdouts cannot influence which view wins. Compare identical labels at layer 14.
    arms = dict(parent=(CONTROL, parent), matched=(CONTROL, weights[CONTROL]),
                selected=(study.KEYS.index(winner), weights[study.KEYS.index(winner)]))
    report = {}
    for name in ('one', 'two', 'history', 'anchors', 'seen'):
        x, y = batch(groups[name])
        preds = {k: (x[:, i] @ w).argmax(-1).tolist() for k, (i, w) in arms.items()}
        report[name] = {}
        for k, pred in preds.items():
            metric = prior.metrics(y, pred, preds['parent'])
            if name in ('one', 'two'):
                metric.update(study.paired(y, pred))
            report[name][k] = dict(pred=pred, metric=metric)
    if report['history']['parent']['metric']['correct'] != 146:
        raise ValueError('Historical decisions changed')
    return dict(selection=selection, winner=winner, report=report, weights=digest(weights.numpy().tobytes()),
                synthetic=True, publishable=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--encode', action='store_true')
    mode.add_argument('--evaluate')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.root
    bank, manifest, output = root/'features.pt', root/'manifest.json', root/'result.json'
    binding = plan()
    groups, reference, parent = inputs()
    if args.encode:
        if root.exists():
            raise FileExistsError(root)
        features = encode(groups, reference)
        if plan() != binding or sha(loader.MODEL/'model.safetensors') != binding['model']:
            raise ValueError('Changed inputs during extraction')
        root.mkdir()
        torch.save(features, bank)
        save(manifest, dict(plan=binding, bank=sha(bank), peak=torch.cuda.max_memory_allocated()))
        print(sha(manifest), features.shape, torch.cuda.max_memory_allocated())
        return
    if args.verify and sha(output) != args.verify:
        raise ValueError('Wrong report')
    expected = args.evaluate or read(output)['manifest']
    if sha(manifest) != expected or read(manifest)['plan'] != binding or sha(bank) != read(manifest)['bank']:
        raise ValueError('Changed experiment')
    result = evaluate(groups, torch.load(bank, weights_only=True, map_location='cpu'), parent)
    result['manifest'] = expected
    if args.verify:
        if read(output) != result:
            raise ValueError('Drift on replay')
    else:
        save(output, result)
    print(sha(output), result['winner'])
    for name, entry in result['report'].items():
        for k, value in entry.items():
            print(name, k, value['metric'])


if __name__ == '__main__':
    main()
