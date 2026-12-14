"""Token-position role probe. External slot spans are diagnostic only."""
import argparse
import re
from pathlib import Path
import sys

from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_semantics as semantic
from scripts import deepseek_spora_full_stream_loader as loader
from spora import research_role_slots as study
from spora.event_ledger import digest

prior, torch, read, save, sha = semantic.prior, semantic.torch, semantic.read, semantic.save, semantic.sha
DATA = ROOT/'data/spora-role-semantics-v1.json'
SOURCE = ROOT/'runs/research/spora-role-evidence-v1-20261215'
PIN = 'a7afc1a5c54574dedaa9d964e5c17c5ccdf0e7f3d95d1ef2df221e2646c89172'
LAYER = 14


def plan():
    if sha(SOURCE/'result.json') != PIN:
        raise ValueError('Changed parent')
    paths = (DATA, Path(__file__), Path(study.__file__), Path(semantic.__file__), Path(loader.__file__))
    return dict(parent=PIN, model=loader.WEIGHT_SHA, layer=LAYER,
                files={p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths})


def rows():
    data = read(DATA)
    return [r for split in data for r in study_rows(data[split], split)]


def study_rows(frames, split):
    return list(__import__('spora.research_role_semantics', fromlist=['cases']).cases(frames, split))


def markers(text, tokenizer):
    statement, separator, question = text.partition('问题：')
    if not separator:
        raise ValueError('Missing question boundary')
    match = re.search(r'谁是(.+?)的(?:交出者|接收者)', question)
    if match is None:
        match = re.search(r'谁保管了(.+?)？', question)
    if match is None:
        raise ValueError('Cannot extract query item')
    item = match.group(1)
    selected = study.select_clause(statement, item, question)
    if selected is None:
        raise ValueError('Query item is ambiguous or missing')
    clause_start, _, clause = selected
    item_start = clause_start + clause.index(item)
    if clause.count(item) != 1:
        raise ValueError('Selected clause is ambiguous')
    clauses = list(study.spans(statement))
    selected_index = next((index for index, span in enumerate(clauses) if span == selected), None)
    if selected_index is None:
        raise ValueError('Selected clause is missing')
    scopes = [(selected_index,)]
    if selected_index + 1 < len(clauses):
        scopes.append((selected_index, selected_index + 1))
    if selected_index > 0:
        scopes.append((selected_index - 1, selected_index))
    names = None
    for scope in scopes:
        positions = []
        for name in ('甲', '乙'):
            found = [clauses[index][0] + offset for index in scope
                     for offset in range(len(clauses[index][2]))
                     if clauses[index][2].startswith(name, offset)]
            if len(found) != 1:
                break
            positions.append(found[0])
        else:
            names = positions
            break
    if names is None:
        raise ValueError('Selected clause names are ambiguous')
    first, second = names
    return (first, second, item_start + len(item) - 1, len(text) - 1)


def token_marker(ids, position, tokenizer, text):
    prefix = tokenizer.encode(text[:position + 1], add_special_tokens=False)
    if not prefix:
        raise ValueError('Empty marker prefix')
    return min(len(prefix)-1, len(ids)-1)


@torch.inference_mode()
def encode(root, texts):
    free, total = torch.cuda.mem_get_info()
    cap = 2200*1024**2
    if free < cap + 384*1024**2:
        raise MemoryError('Insufficient VRAM')
    torch.cuda.set_per_process_memory_fraction(cap/total)
    depth = LAYER + 1
    count = read(loader.MODEL/'config.json')['num_hidden_layers']
    model = loader.load_full_streamed(skip_replaced=tuple(range(depth, count)), stage_embeddings=True)
    del model.model.layers[depth:]
    model.lm_head = torch.nn.Identity()
    tokenizer = prior.review.audit.tokenizer()
    result = {}
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        input_ids = torch.tensor([ids])
        embeds = model.model.embed_tokens(input_ids).to('cuda')
        hidden = model.model(inputs_embeds=embeds, output_hidden_states=True, use_cache=False).hidden_states[LAYER][0].float()
        positions = markers(text, tokenizer)
        indexes = [token_marker(ids, p, tokenizer, text) for p in positions]
        result[text] = F.normalize(hidden[indexes], dim=-1).cpu()
    root.mkdir(exist_ok=False)
    torch.save(result, root/'features.pt')
    save(root/'manifest.json', dict(plan=plan(), features=sha(root/'features.pt'),
                                    count=len(result), peak=torch.cuda.max_memory_allocated()))
    print(sha(root/'manifest.json'), len(result), torch.cuda.max_memory_allocated())


def evaluate(root, rows, features):
    groups = {split: [r for r in rows if r['split'] == split] for split in ('train', 'dev', 'one', 'two')}
    train = groups['train']
    head = study.fit(torch.stack([features[r['text']] for r in train]),
                     [r['label'] for r in train])
    report = {}
    for split, current in groups.items():
        x = torch.stack([features[r['text']] for r in current])
        pred = study.predict(x, head).tolist()
        labels = [r['label'] for r in current]
        report[split] = dict(metrics=semantic.study.score(labels, pred, current), pred=pred, labels=labels,
                             forms=study.invariance(current, pred))
    return dict(parent=PIN, weights=digest(head.numpy().tobytes()), report=report,
                synthetic=True, publishable=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--encode', action='store_true')
    mode.add_argument('--evaluate')
    mode.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    current = rows()
    texts = [r['text'] for r in current]
    manifest, output = args.root/'manifest.json', args.root/'result.json'
    if args.encode:
        if args.root.exists():
            raise FileExistsError(args.root)
        encode(args.root, texts)
        return
    expected = args.evaluate or read(output)['manifest']
    if sha(manifest) != expected or read(manifest)['plan'] != plan() or sha(args.root/'features.pt') != read(manifest)['features']:
        raise ValueError('Changed slot extraction')
    features = torch.load(args.root/'features.pt', map_location='cpu', weights_only=True)
    if list(features) != texts:
        raise ValueError('Changed text order')
    result = evaluate(args.root, current, features)
    result['manifest'] = expected
    if args.verify:
        if sha(output) != args.verify or read(output) != result:
            raise ValueError('Slot replay drift')
    else:
        save(output, result)
    print(sha(output), result['weights'])
    for split, item in result['report'].items():
        print(split, item['metrics'], item['forms'])


if __name__ == '__main__':
    main()
