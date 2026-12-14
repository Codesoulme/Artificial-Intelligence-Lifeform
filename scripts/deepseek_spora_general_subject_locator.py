"""Train a frozen-feature, multi-type subject span locator in isolation."""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import pyarrow.parquet as parquet
import torch
from torch import nn
from torch.nn import functional as F

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.audit_duie_subject_relations import SOURCE as DUIE, SOURCE_SHA as DUIE_SHA
from scripts.deepseek_cluener_locator_train import TRAIN, TRAIN_SHA
from scripts.deepseek_cluener_span_audit import SOURCE as CLUE, SOURCE_SHA as CLUE_SHA
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_dialogue_replay import NONE
from scripts.deepseek_spora_joint_span_dialogue_audit import CASES
from scripts.deepseek_spora_joint_span_probe import MAX_SPAN, SpanSelector
from scripts.deepseek_spora_natural_observation_transaction_pilot import route
from scripts.deepseek_spora_natural_write_span_diagnostic import selected_text
from scripts.deepseek_spora_subject_span_type_probe import OUT as TYPE, prepare_duie, token_span
from scripts.deepseek_spora_subject_type_cluener_audit import select as select_clue
from scripts.deepseek_spora_subject_type_news_replay import select_train

OUT = ROOT / 'runs/deepseek-spora-general-subject-locator-v2-20261116'


def extract(chat, rows):
    output = []
    for offset in range(0, len(rows), 8):
        batch = rows[offset:offset + 8]
        requests = [{'text': row['text'], 'start': 0, 'end': 0, 'positive': True} for row in batch]
        vectors, masks, offsets, starts = route.feature_batch(chat.base, chat.tokenizer, requests)
        with torch.inference_mode():
            token_vectors = torch.cat([F.layer_norm(vectors[:, i].float(), (vectors.shape[-1],))
                                       for i in range(2)], dim=-1)
        for i, row in enumerate(batch):
            length = masks.shape[1]
            char_start = int(starts[i])
            subject_mask = masks[i, :length] & (offsets[i, :length, 0] >= char_start) \
                           & (offsets[i, :length, 1] <= char_start + len(row['text'])) \
                           & (offsets[i, :length, 1] > offsets[i, :length, 0])
            if row['label'] is None:
                gold = torch.zeros(length, dtype=torch.bool)
                exact = True
            else:
                gold, exact = token_span(offsets[i, :length], char_start, row['left'], row['right'], subject_mask)
            output.append({'row': row, 'features': token_vectors[i, :length].clone(),
                           'vectors': vectors[i, :, :length].clone(), 'mask': masks[i, :length].clone(),
                           'subject_mask': subject_mask, 'offsets': offsets[i, :length].clone(),
                           'start': char_start, 'gold': gold, 'representable': exact})
        print(json.dumps({'prepared': min(offset + 8, len(rows)), 'total': len(rows)}), flush=True)
    return output


def pack(items):
    length = max(item['features'].shape[0] for item in items)
    x = torch.zeros(len(items), length, items[0]['features'].shape[-1])
    mask = torch.zeros(len(items), length, dtype=torch.bool)
    target = torch.zeros(len(items), dtype=torch.long)
    usable = torch.ones(len(items), dtype=torch.bool)
    for i, item in enumerate(items):
        n = len(item['mask'])
        x[i, :n] = item['features']
        mask[i, :n] = item['subject_mask']
        if item['row']['label'] is not None:
            indices = item['gold'].nonzero(as_tuple=True)[0]
            if (not item['representable'] or not len(indices) or len(indices) > MAX_SPAN
                    or int(indices[-1] - indices[0] + 1) != len(indices)):
                usable[i] = False
            else:
                target[i] = 1 + int(indices[0]) * length + int(indices[-1])
    return x, mask, target, usable


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(50161)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'train_data': TRAIN, 'clue': CLUE, 'duie': DUIE,
             'type': TYPE / 'head.pt', 'type_report': TYPE / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    report = json.loads(paths['type_report'].read_text(encoding='utf-8'))
    type_data = torch.load(paths['type'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['train_data'] != TRAIN_SHA
            or hashes['clue'] != CLUE_SHA or hashes['duie'] != DUIE_SHA
            or hashes['type'] != report['head_sha256']
            or any(type_data['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    clue = parquet.read_table(CLUE).to_pylist()
    duie = prepare_duie(parquet.read_table(DUIE).to_pylist())
    training = select_train(parquet.read_table(TRAIN).to_pylist(), clue)
    excluded_texts = {row['text'] for row in duie}
    excluded_subjects = {row['text'][row['left']:row['right']] for row in duie}
    training = [row for row in training if row['text'] not in excluded_texts
                and row['text'][:row['entity_length']] not in excluded_subjects]
    clue_eval = select_clue(clue)
    for row in training + clue_eval:
        row.update(left=0, right=row['entity_length'], label=int(row['label'] == 'name'))
    no_entity_train = [{'text': text, 'label': None} for text in NONE]
    no_entity_eval = [{'text': text, 'label': None} for group, text, _ in CASES if group == 'none']
    if {row['text'] for row in no_entity_train} & {row['text'] for row in no_entity_eval}:
        raise ValueError('No-entity text overlap')
    groups = {'train': training + no_entity_train, 'clue': clue_eval,
              'duie': duie, 'no_entity': no_entity_eval}
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-general-subject-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        data = {}
        for group, rows in groups.items():
            data[group] = extract(chat, rows)
            print(json.dumps({'part': group, 'rows': len(rows)}), flush=True)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected working individual')
    train_x, train_mask, targets, usable = pack(data['train'])
    candidate = SpanSelector(train_x.shape[-1])
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=.00005, weight_decay=.01)
    for _ in range(250):
        loss = F.cross_entropy(candidate(train_x[usable], train_mask[usable]), targets[usable])
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    locator_data = torch.load(route.LOCATOR / 'locator.pt', map_location='cpu', weights_only=True)
    old = nn.Linear(locator_data['state']['weight'].shape[1], 1).eval()
    old.load_state_dict(locator_data['state'], strict=True)
    type_head = nn.Linear(type_data['state']['weight'].shape[1], 1).eval()
    type_head.load_state_dict(type_data['state'], strict=True)
    results = {}
    with torch.inference_mode():
        for group in ('clue', 'duie', 'no_entity'):
            items = data[group]
            x, mask, _, _ = pack(items)
            scores = candidate(x, mask)
            width = x.shape[1]
            rows = []
            for i, item in enumerate(items):
                choice = int(scores[i].argmax())
                chosen = torch.zeros(len(item['mask']), dtype=torch.bool)
                if choice:
                    left, right = divmod(choice - 1, width)
                    if right >= len(chosen):
                        raise ValueError('Selected padding token')
                    chosen[left:right + 1] = True
                previous, previous_single = route.single_span_mask(old(item['features']).squeeze(-1).sigmoid(), item['mask'])
                row = item['row']
                expected = None if row['label'] is None else row['text'][row['left']:row['right']]
                outcome = {'label': row['label'], 'gold_representable': item['representable']}
                for name, selected, single in (('previous', previous, previous_single), ('candidate', chosen, bool(choice))):
                    text = selected_text(row['text'], selected, item['offsets'], item['start']) if single else None
                    available = text is not None
                    exact = text == expected
                    type_correct = False
                    if available and row['label'] is not None:
                        vectors = item['vectors'].unsqueeze(0)
                        sentence = route.pool(vectors, item['mask'].unsqueeze(0))
                        subject = route.pool(vectors, selected.unsqueeze(0))
                        probability = float(type_head(torch.cat([sentence, subject], dim=-1)).sigmoid().item())
                        type_correct = (probability >= .5) == bool(row['label'])
                    outcome[name] = {'available': available, 'exact': exact,
                                     'span_and_type_correct': bool(exact and type_correct)}
                rows.append(outcome)
            summary = {}
            for label, name in ((1, 'person'), (0, 'nonperson'), (None, 'no_entity')):
                subset = [row for row in rows if row['label'] == label]
                if not subset:
                    continue
                summary[name] = {'cases': len(subset), 'representable': sum(row['gold_representable'] for row in subset)}
                for head_name in ('previous', 'candidate'):
                    summary[name][head_name] = {key: sum(row[head_name][key] for row in subset)
                                                for key in ('available', 'exact', 'span_and_type_correct')}
            results[group] = {'summary': summary, 'rows': rows}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    OUT.mkdir()
    torch.save({'state': candidate.state_dict(), 'max_span': MAX_SPAN, 'source_sha256': hashes}, OUT / 'head.pt')
    result = {'results': results, 'train_total': len(data['train']), 'train_usable': int(usable.sum()),
              'source_sha256': hashes, 'head_sha256': runtime.sha(OUT / 'head.pt'),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Small weakly labeled news training data and authored no-entity sentences.',
                              'Evaluation sets and no-entity examples previously examined; not a sealed benchmark.',
                              'News entity type may not identify a grammatical subject; DuIE annotations can be incomplete.',
                              'Synthetic no-entity training does not prove rejection on natural negatives.',
                              'No calibrated threshold, real identity, memory write, persistence or history test.',
                              'DuIE license unspecified; DuIE used for local inference only.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({name: item['summary'] for name, item in results.items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
