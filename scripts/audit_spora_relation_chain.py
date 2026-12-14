"""Learn relational writes from dialogue and verify two tensor reads by intervention."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_draft_semantics import (
    FILES, MODEL, SEED, AutoTokenizer, FrozenTurnFeatures, atomic_save, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, store_json, torch, using,
)
from spora.research_relation_chain import RelationBinding, chain_read, encode_associations


TRAIN = (
    ('墨春组', '溪南组', '黄格册', '青边册', '471638', '240915'),
    ('银线班', '东云班', '新枣盒', '北檐盒', '587216', '714603'),
    ('折巾队', '数灯队', '白藤夹', '蓝纸夹', '236095', '928713'),
    ('红绒组', '平川组', '细芦罐', '小溪罐', '248139', '569872'),
    ('巡山组', '修路组', '马鞍袋', '花木袋', '874136', '639814'),
    ('静石组', '飞沙组', '树荫筐', '石桥筐', '334720', '613489'),
    ('点竹班', '纺花班', '雨斑台', '石斑台', '941072', '390275'),
    ('抄页队', '抬书队', '浪白匣', '屏风匣', '182703', '509127'),
)
HELD = (
    ('白桦组', '雨竹组', '青袋册', '橙页册', '429713', '862507'),
    ('纸作组', '木作组', '银扣盒', '松皮盒', '704518', '236947'),
    ('量井班', '落粉班', '雪沙夹', '酒红夹', '410736', '659728'),
    ('方杉队', '圆石队', '灰湾匣', '栗砖匣', '186504', '590421'),
)
FORMATS = {
    'train': (
        '{s0}用{o0}，{s1}用{o1}。',
        '{o0}属于{s0}；{o1}属于{s1}。',
        '保存这两笔：{s1}登记{o1}，另把{s0}登记成{o0}。',
        '先核对{o1}是{s1}那一项。再核对{o0}对应{s0}。',
        '说清楚我核对的两项，{s0}取{o0}。另一项{o1}归{s1}。',
        '两条都对，{o0}是{s0}那一项，然后{s1}联系{o1}。',
    ),
    'held': (
        '这次记一下{s0}安排使用{o0}，{s1}安排使用{o1}。',
        '{o1}划到{s1}名下；{s0}这项以{o0}为准。',
        '我给两项分别登记：{s0}的记作{o0}；{s1}的记作{o1}。',
        '另一项先说，{s1}是{o1}。回到刚才，{o0}才是{s0}负责的那项。',
    ),
}


def supervision(split):
    scenes = TRAIN if split == 'train' else HELD
    for index, scene in enumerate(scenes):
        subjects, objects, codes = scene[:2], scene[2:4], scene[4:]
        for family, pattern in enumerate(FORMATS[split]):
            for swap_first, swap_second in ((False, False), (True, False), (False, True), (True, True)):
                pairs = []
                for source, values, swap in ((subjects, objects, swap_first), (objects, codes, swap_second)):
                    mapping = (1, 0) if swap else (0, 1)
                    statement = pattern.format(s0=source[0], s1=source[1], o0=values[mapping[0]], o1=values[mapping[1]])
                    pairs.append({'text': statement, 'subjects': source, 'objects': values, 'target': mapping})
                yield {'scene': index, 'wording': family, 'swapped': (swap_first, swap_second),
                       'subjects': subjects, 'objects': objects, 'codes': codes, 'edges': pairs}


def span(text, name):
    if text.count(name) != 1:
        raise ValueError('Each candidate must have one identifiable mention')
    start = text.index(name)
    return start, start + len(name)


def pair_features(extractor, groups):
    pairs = [relation for record in groups for relation in record['edges']]
    text = tuple(dict.fromkeys(row['text'] for row in pairs))
    activations = extractor(text)
    index = dict(zip(text, activations, strict=True))
    subjects, objects, positions, labels = [], [], [], []
    for row in pairs:
        message = row['text']
        left, right = (tuple(span(message, word) for word in row[side]) for side in ('subjects', 'objects'))
        sequence = index[message]

        def pool(offsets):
            return torch.stack([sequence[a:b].float().mean(0) for a, b in offsets])

        dist = []
        for a, b in left:
            signals = []
            for c, d in right:
                signed = (c + d - a - b) * 0.5
                gap = message[min(b, d):max(a, c)]
                boundaries = len(re.findall(r'[，；。！？]', gap))
                signals.append((signed / 20, abs(signed) / 20, float(boundaries > 0), float(boundaries) / 4))
            dist.append(signals)
        subjects.append(pool(left))
        objects.append(pool(right))
        positions.append(dist)
        labels.append(row['target'])
    return torch.stack(subjects), torch.stack(objects), torch.tensor(positions), torch.tensor(labels)


def fit(head, data):
    subjects, objects, positions, labels = data
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0015)
    rng = torch.Generator().manual_seed(SEED)
    trace = []
    for _ in range(20):
        losses = []
        for ix in torch.randperm(len(labels), generator=rng).split(24):
            prediction = head(subjects[ix], objects[ix], positions[ix])
            loss = F.cross_entropy(prediction.flatten(0, 1), labels[ix].flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        trace.append(sum(losses) / len(losses))
    return trace


def key_vectors(tokenizer, table, words):
    tokens = [tokenizer.encode(word, add_special_tokens=False) for word in words]
    return F.normalize(torch.stack([table[ids].mean(0) for ids in tokens]), dim=-1)


def evaluate(tokenizer, table, cases, bindings):
    rows = []
    scores = Counter()
    codebook = F.normalize(table, dim=-1)
    for sample, pair in zip(cases, bindings, strict=True):
        # The prompt need only identify the first subject. All related values are
        # recovered from the two per-dialogue fast-weight matrices.
        subject_keys = key_vectors(tokenizer, table, sample['subjects'])
        object_keys = key_vectors(tokenizer, table, sample['objects'])
        token_ids = [tokenizer.encode(word, add_special_tokens=False) for word in sample['codes']]
        if len({len(ids) for ids in token_ids}) != 1:
            raise ValueError('The experimental readout needs a common value width')
        value_targets = codebook[torch.tensor(token_ids)].flatten(1)
        assignment, access = pair
        actual = [record['target'] for record in sample['edges']]
        first = encode_associations(subject_keys, object_keys[assignment])
        second = encode_associations(object_keys, value_targets[access])
        swapped = encode_associations(object_keys, value_targets[access.flip(0)])
        for query in (0, 1):
            expected_object = actual[0][query]
            expected_code = actual[1][expected_object]
            first_out, readback = chain_read(first, second, subject_keys[query])
            _, replaced = chain_read(first, swapped, subject_keys[query])
            _, empty = chain_read(first, None, subject_keys[query])
            seen_object = int((object_keys @ F.normalize(first_out, dim=-1)).argmax())
            value = tokenizer.decode((F.normalize(readback.view(len(token_ids[0]), -1), dim=-1)
                                      @ codebook.T).argmax(-1).tolist()) if readback is not None else None
            changed = tokenizer.decode((F.normalize(replaced.view(len(token_ids[0]), -1), dim=-1)
                                        @ codebook.T).argmax(-1).tolist()) if replaced is not None else None
            expected_swap = sample['codes'][int(access.flip(0)[int(assignment[query])])]
            expected_model = sample['codes'][int(access[int(assignment[query])])]
            scores['total'] += 1
            scores['first'] += seen_object == expected_object
            scores['second_writer'] += int(access[expected_object]) == expected_code
            scores['answer'] += value == sample['codes'][expected_code]
            scores['write_read_consistent'] += seen_object == int(assignment[query]) and value == expected_model
            scores['swap_effect_on_distinct_values'] += value != changed and changed == expected_swap
            scores['swap_distinct_values'] += int(access[0]) != int(access[1])
            scores['empty'] += empty is None
            rows.append({'scene': sample['scene'], 'wording': sample['wording'], 'swapped': sample['swapped'],
                         'subject': sample['subjects'][query], 'object': sample['objects'][seen_object],
                         'expected_object': sample['objects'][expected_object], 'answer': value,
                         'expected': sample['codes'][expected_code], 'swap_answer': changed})
    return {'metrics': dict(scores), 'rows': rows}


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    files = (Path(__file__), Path('spora/research_relation_chain.py'), Path('spora/research_ttt_ntp.py'),
             args.checkpoint, *(MODEL / name for name in FILES),
             *(args.layer22 / name for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in files}
    if set(word for scene in TRAIN for word in scene) & set(word for scene in HELD for word in scene):
        raise ValueError('A holdout term leaked into training')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    layers = load_recurrent_replacements(decoder, (args.layer22,), sources[args.checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('Expected the verified layer-22 candidate')
    cases = {name: list(supervision(name)) for name in ('train', 'held')}
    extractor = FrozenTurnFeatures(decoder, tokenizer, depth=23, single_sequence=True)
    with using(layers, 'recurrent'):
        data = {}
        for group, rows in cases.items():
            data[group] = pair_features(extractor, rows)
            print('features', group, len(rows), flush=True)
    head = RelationBinding(base.config.hidden_size)
    trace = fit(head, data['train'])
    test = data['held']
    artifact = args.output / 'binding.pt'
    atomic_save({'weights': head.state_dict(), 'sources': {str(k): v for k, v in sources.items()},
                 'individual_sha256': identity, 'depth': 23}, artifact)
    loaded = RelationBinding(base.config.hidden_size)
    loaded.load_state_dict(torch.load(artifact, weights_only=True, map_location='cpu')['weights'], strict=True)
    with torch.inference_mode():
        bindings = loaded.eval()(*test[:3]).argmax(-1)
        comparison = head.eval()(*test[:3]).argmax(-1)
        if not torch.equal(bindings, comparison):
            raise ValueError('Reloaded relation binding changed')
        table = base.get_input_embeddings().weight.detach()
        # Reuse the same fixed subset of lexical coordinates in each evaluation.
        table = table[:, ::24].float().cpu().contiguous()
        supervised = test[-1].view(-1, 2, 2)
        learned = bindings.view(-1, 2, 2)
        nearest = test[2][:, :, :, 1].argmin(-1).view(-1, 2, 2)
        results = {arm: evaluate(tokenizer, table.cpu(), cases['held'], predictions)
                   for arm, predictions in (('oracle', supervised), ('nearest', nearest), ('learned', learned))}
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(path) != value for path, value in sources.items()):
        raise ValueError('A verified input or original individual changed')
    print({arm: record['metrics'] for arm, record in results.items()}, flush=True)
    store_json(args.output / 'result.json', {'results': results, 'sizes': {k: len(v) for k, v in cases.items()},
               'training_loss': trace, 'weights_sha256': digest(artifact), 'sources': {str(k): v for k, v in sources.items()},
               'individual_sha256': identity, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'output'):
        cli.add_argument(name, type=Path)
    main(cli.parse_args())
