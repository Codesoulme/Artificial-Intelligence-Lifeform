"""Use existing relation-state values to distinguish a replacement from a reaffirmation."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_relation_updates import (
    DEV, FILES, HELD, MODEL, SEED, TRAIN, AutoTokenizer, FrozenTurnFeatures, RelationBinding, RelationTurnGate,
    atomic_save, digest, enrich, evidence_features, extend_positions, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, replay, route_features, scenes, store_json, torch, using,
)


FRESH = (
    ('汀布班', '枫渡班', '亮铜架', '深青架', '215179', '390751'),
    ('蓝竹组', '芝页组', '山杏匣', '荷光匣', '746215', '934508'),
    ('澄石队', '池竹队', '竹面盒', '赤木盒', '563417', '793462'),
    ('三风组', '木华组', '金枫盘', '藤野盘', '247195', '931542'),
)


def annotated(split):
    for case in scenes(split):
        case = enrich(case) if split == 'train' else case
        turns = []
        for i, row in enumerate(case['turns']):
            marker = 0 if not row['type'] else 2 if i in (4, 5, 9, 10, 11, 12) else 1
            turns.append({**row, 'mode': marker})
        if split == 'train':
            a, b = case['topics']
            p, q = case['objects']
            x, y = list(turns[1]['update'].values())
            turns.extend((
                {'text': f'再核对一遍，{a}仍然用{p}，别误写成{q}。', 'type': 0, 'update': {}, 'mode': 0},
                {'text': f'{q}的编号还是{y}，我确认的是原来的编号，不换。', 'type': 0, 'update': {}, 'mode': 0},
                {'text': f'照之前的安排走：{a}留原有{p}，{b}继续{q}，无需更新。', 'type': 0, 'update': {}, 'mode': 0},
            ))
        yield {**case, 'turns': turns}


def fresh():
    for idx, source in enumerate(FRESH):
        for reverse in (False, True):
            a,b,p,q,x,y = source
            if reverse:
                a,b,p,q,x,y = b,a,q,p,y,x
            z = str(872406 + idx*631 + 13*reverse)
            turns = (
                (f'将两条对应加入清单，{a}分到{p}，{b}分到{q}。', 1, 1, {a:p,b:q}),
                (f'正式贴签：{p}编号为{x}，{q}编号为{y}。', 2, 1, {p:x,q:y}),
                (f'重申一下，{a}继续拿{p}，现在不用{q}，登记照旧。', 0, 0, {}),
                (f'不改号码，我只是重说一遍：{q}目前还是{y}。', 0, 0, {}),
                (f'{q}接了{a}这一项，{p}从该组的登记里去掉。', 1, 2, {a:q}),
                (f'{q}这项挂上{z}号，先前的{y}号到此失效。', 2, 2, {q:z}),
                (f'有人提议把{a}还原到{p}，这条还没定。', 0, 0, {}),
                (f'如果有人说{q}上还写着{y}号，应该问谁核实？', 0, 0, {}),
            )
            yield {'topics': (a,b), 'objects': (p,q), 'turns': [
                {'text':s,'type':t,'mode':m,'update':change} for s,t,m,change in turns]}


class RevisionMode(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.mode = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, 48),
                                  nn.GELU(), nn.Linear(48, 3))

    def forward(self, features):
        return self.mode(features.float())


def fit(model, features, labels):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(SEED)
    trace = []
    for _ in range(35):
        for batch in torch.randperm(len(labels), generator=rng).split(24):
            loss = F.cross_entropy(model(features[batch]), labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        trace.append(float(loss.detach()))
    return trace


def targets(cases):
    return torch.tensor([turn['mode'] for case in cases for turn in case['turns']])


@torch.inference_mode()
def infer(model, features, threshold):
    confidence, classes = model(features).softmax(-1).max(-1)
    return torch.where(confidence.ge(threshold), classes, 0)


def select_revision_args(labels, modes):
    return [route if mode else 0 for route, mode in zip(labels,modes,strict=True)], [mode == 2 for mode in modes]


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    packed = args.update / 'gate.pt'
    previous = args.update / 'result.json'
    files = (Path(__file__), Path('scripts/audit_spora_relation_updates.py'), Path('spora/research_relation_updates.py'),
             Path('spora/research_relation_chain.py'), args.checkpoint, packed, previous, *(MODEL / name for name in FILES),
             *(args.layer22 / name for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in files}
    if json.loads(previous.read_text(encoding='utf-8'))['weights_sha256'] != sources[packed]:
        raise ValueError('Unverified write policy file')
    saved = torch.load(packed, weights_only=True, map_location='cpu')
    previous_inputs = {Path(path).resolve(): digest for path,digest in saved['sources'].items()}
    if any(previous_inputs.get(file.resolve()) != sources[file]
           for file in (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / name for name in FILES))):
        raise ValueError('Candidate was trained with different base weights')

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    model = runtime.decoder.eval().requires_grad_(False)
    if model.position_table_max_position < 2048:
        extend_positions(model, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != saved['individual_sha256']:
        raise ValueError('Candidate belongs to another frozen individual')
    layers = load_recurrent_replacements(model, (args.layer22,), sources[args.checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('Expected the verified layer-22 candidate')

    groups = {split:list(annotated(split)) for split in ('train','calibration','held')}
    groups['fresh'] = list(fresh())
    mentioned = {word for row in (*TRAIN,*DEV,*HELD) for word in row}
    if mentioned.intersection(word for row in FRESH for word in row):
        raise ValueError('New register names or values overlap earlier data')
    extractor = FrozenTurnFeatures(model, tokenizer, depth=23, single_sequence=True)
    with using(layers, 'recurrent'):
        hidden = {key: evidence_features(extractor, cases) for key,cases in groups.items()}
    encoded = {key: route_features(cases,hidden[key]) for key,cases in groups.items()}
    width = base.config.hidden_size
    gate = RelationTurnGate(width).eval().requires_grad_(False)
    gate.load_state_dict(saved['weights'], strict=True)
    writer = RelationBinding(width).eval().requires_grad_(False)
    writer.load_state_dict(saved['candidate_writer'], strict=True)

    mode = RevisionMode(width)
    trace = fit(mode, encoded['train'][0], targets(groups['train']))
    mode.eval().requires_grad_(False)
    dev_labels = targets(groups['calibration'])
    dev_input = encoded['calibration'][0]

    def rank(t):
        guess = infer(mode, dev_input, t)
        mistakes = int((guess.ne(0) & guess.ne(dev_labels)).sum())
        correct = int(guess.eq(dev_labels).sum())
        return correct - 2 * mistakes, correct, t
    cutoff = max((.45,.55,.65,.75,.85,.9,.95),key=rank)
    output = args.output / 'revision-mode.pt'
    atomic_save({'weights':mode.state_dict(), 'cutoff':cutoff, 'sources':{str(k):v for k,v in sources.items()},
                 'individual_sha256':identity},output)
    mode.load_state_dict(torch.load(output,weights_only=True,map_location='cpu')['weights'],strict=True)

    table = base.get_input_embeddings().weight.detach()[:,::24].float().cpu().contiguous()
    results = {}
    for split in ('held','fresh'):
        cases = groups[split]
        vector, allowed, gold_relations = encoded[split]
        with torch.inference_mode():
            confidence, raw = gate(vector, allowed).softmax(-1).max(-1)
            labels = torch.where(confidence.ge(saved['cutoff']),raw,0).tolist()
            predicted = infer(mode,vector,cutoff).tolist()
            routed, revisions = select_revision_args(labels,predicted)
            gold_modes = targets(cases).tolist()
            _, expected_revisions = select_revision_args(gold_relations.tolist(),gold_modes)
            options = (('previous',labels,None),('mode_only',routed,None),('state_aware',routed,revisions),
                       ('given_mode_and_type',gold_relations.tolist(),expected_revisions))
            arms = {key:replay(cases,hidden[split],selected,writer,table,tokenizer,revisions=replace)
                    for key,selected,replace in options}
        result = {'arms':arms,'mode_counts':dict(Counter(f'{gold}->{guess}' for gold,guess in zip(gold_modes,predicted,strict=True)))}
        results[split]=result
        print(split,{key:value['summary'] for key,value in arms.items()},result['mode_counts'],flush=True)

    if identity != frozen_digest(runtime.organism,runtime.state) or any(digest(path)!=value for path,value in sources.items()):
        raise ValueError('An original model input or individual changed')
    store_json(args.output / 'result.json',{'splits':results,'cutoff':cutoff,'calibration':rank(cutoff),'trace':trace,
               'sources':{str(k):v for k,v in sources.items()},'individual_sha256':identity,'weights_sha256':digest(output),
               'seconds':perf_counter()-started,'peak_cuda_bytes':torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','layer22','update','output'):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
