"""Train and compare page prediction and event-time reference prediction."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_automatic_history_routing_20261121 import score
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_pooled_address import extract
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import grow, query
from spora.internal_memory import enable_event_key_index, enable_independent_provenance, observe_sourced
from spora.research_temporal_intent import ordered_question
from spora.research_temporal_reference import REFERENCE_CLASSES, temporal_reference_controls
from train_awake_fused_state_reader_20261121 import configure_fused_state


SEED = 41821
FEATURE_INDICES = (6, 18)
TRAIN_NAMES = ('小齐', '何卫东', '刘晓敏', '肖文君')
HELD_NAMES = ((12, '岑子路'), (37, '方语珊'))
ORDINALS = ('一', '二', '三', '四', '五')
ALIGNED = (0, 1, 2, 3, 4)
PACKED = (0, 0, 1, 1, 2)

TRAIN_CURRENT = (
    '现在{name}的饮品偏好是什么？', '请说一下{name}此刻最想喝什么。',
    '现行记录里给{name}选了什么饮料？', '麻烦查一下{name}目前的饮品选择。',
    '{name}最新登记的饮品是哪种？', '眼下{name}喜欢喝哪个？',
    '到目前为止，{name}最想要哪种喝的？', '按照当前档案，{name}选的是哪款饮料？',
)
TRAIN_ORDINAL = (
    '按时间排序，{name}的第{n}条饮品记录是什么？',
    '{name}在第{n}回登记的时候说要喝什么？',
    '翻阅第{n}份档案，替{name}记下的是什么饮料？',
    '把{name}的登记按从旧到新排，第{digit}个饮品选项是什么？',
    '查第{digit}条历史记录，{name}当时喝什么？',
    '{name}的第{n}笔有效登记填了哪种饮料？',
    '第{digit}轮登记中，{name}说的是哪样饮品？',
    '饮品表从第一份往后看，读出{name}第{n}个版本的值。',
)
TRAIN_BEFORE = (
    '在最后一次更正之前，{name}的饮料登记是什么？',
    '{name}最近一次修改以前填写的是哪样饮品？', '上回更新前，{name}爱喝哪种饮料？',
    '请告诉我{name}在最后一回改动以前的饮品选择。',
    '最近的更正还没发生时，{name}选了什么喝的？',
    '{name}最近一次换饮料之前，记录里是哪种？',
    '查{name}最近那次变更发生前的饮品。', '上一次调整前，{name}填的饮品是什么？',
)
TRAIN_ABSTAIN = (
    '{name}喝的是什么？', '告诉我{name}的饮品信息。', '记得{name}选哪款吗？',
    '把「{name}第{n}次登记喝什么」翻译成英文。',
    '第{n}次和最新的都有，我还没决定查{name}哪次。',
    '帮我写个例句，用到「{name}最后一次修改以前」。',
    '记录里有好几个版本，{name}喝哪种？', '不用查{name}现在喝什么，把这句话读出来。',
)

HELD_FORMS = (
    {'current': '以今天仍然有效的那份为准，{name}要的是哪种饮料？',
     'ordinal': '取{name}所报饮品从旧到新排列的第{n}项。那项填了什么？',
     'before_latest': '{name}上回喝的东西被换掉时，换下的是哪款？',
     'abstain': ('档案有几笔，{name}到底要喝什么来着？',
                 '请把“{name}第3次选了什么喝的”这句改写一下。')},
    {'current': '{name}当前生效的那一版上写的是哪种喝的？',
     'ordinal': '只算有效的登记，从第一份起数到第{digit}份，{name}记的是哪款？',
     'before_latest': '在{name}末次改口的那个节点，作废的是什么饮品？',
     'abstain': ('我还没说查哪一版，能告诉我{name}选了什么吗？',
                 '假设有人问“{name}最近一次更新前爱喝什么”，帮我把问题缩短。')},
)


def questions_for_training():
    rows = []
    for name in TRAIN_NAMES:
        for label, templates in ((0, TRAIN_CURRENT), (6, TRAIN_BEFORE), (7, TRAIN_ABSTAIN)):
            for index, template in enumerate(templates):
                rows.append((template.format(name=name, n=ORDINALS[index % len(ORDINALS)]), label))
        for ordinal, number in enumerate(ORDINALS, 1):
            rows.extend((template.format(name=name, n=number, digit=ordinal), ordinal)
                        for template in TRAIN_ORDINAL)
    return rows


def questions_for_evaluation():
    rows = []
    for (key, name), forms in zip(HELD_NAMES, HELD_FORMS, strict=True):
        rows.append((key, forms['current'].format(name=name), 0))
        rows.extend((key, forms['ordinal'].format(name=name, n=number, digit=ordinal), ordinal)
                    for ordinal, number in enumerate(ORDINALS, 1))
        rows.append((key, forms['before_latest'].format(name=name), 6))
        rows.extend((key, template.format(name=name), 7) for template in forms['abstain'])
    return rows


def fit(vectors, labels, classes):
    torch.manual_seed(SEED)
    head = torch.nn.Sequential(torch.nn.LayerNorm(vectors.shape[1]), torch.nn.Linear(vectors.shape[1], 48),
                               torch.nn.GELU(), torch.nn.Linear(48, classes))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(22):
        for batch in torch.randperm(len(labels), generator=generator).split(32):
            loss = torch.nn.functional.cross_entropy(head(vectors[batch]), labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return head.eval()


def build_history(organism, layout, values):
    state = enable_event_key_index(organism, fresh_controlled_state(organism))
    state = enable_independent_provenance(organism, state)
    state = grow(organism, state, pages=4)
    width = organism.config.time_count
    keys = list(values)
    noise = [key for key in range(organism.config.key_count) if key not in values]
    events = {key: [] for key in keys}
    for page in range(5):
        scheduled = [(key, values[key][i], i) for i, bank in enumerate(layout) if bank == page for key in keys]
        expected = [*scheduled, *((key, values[key][-1], None) for key in keys if page == 4)]
        for local in range(width):
            if local < len(expected):
                key, value, version = expected[local]
            else:
                key = noise[(local - len(expected)) % len(noise)]
                value, version = (3 * local + page) % len(WORDS), None
            state, decision = observe_sourced(organism, state, key, value, 'direct', 1.)
            if version is not None:
                if decision['action'] != ('new' if version == 0 else 'correct') or not decision['current_write']:
                    raise ValueError(f'Unexpected observation decision for key {key}, version {version}')
                events[key].append(decision['history_time'])
            elif local < len(expected) and decision['action'] not in ('repeat', 'support'):
                raise ValueError(f'Unexpected duplicate decision for key {key}')
    return state, events


def selected_event(slot, gold_time, width):
    # The page classifier receives the true within-page offset as a control.
    if slot == 0 or slot == 6:
        return None
    return (slot - 1) * width + (0 if gold_time is None else gold_time % width)


def summarize(details):
    positives = [row for row in details if row['label'] != 7]
    negatives = [row for row in details if row['label'] == 7]
    return {'positive_total': len(positives), 'no_read_total': len(negatives),
            'native_recall': sum(row['native_correct'] for row in positives),
            'reference_labels_correct': sum(row['relation_prediction'] == row['label'] for row in details),
            'reference_events_correct': sum(row['relation_event_correct'] for row in positives),
            'page_events_correct': sum(row['page_event_correct'] for row in positives),
            'reference_answers_correct': sum(row['relation_answer_correct'] for row in positives),
            'page_answers_correct': sum(row['page_answer_correct'] for row in positives),
            'oracle_answers_correct': sum(row['oracle_answer_correct'] for row in positives),
            'reference_negative_no_read': sum(not row['relation_reads'] for row in negatives),
            'page_negative_no_read': sum(not row['page_reads'] for row in negatives)}


@torch.inference_mode()
def evaluate(decoder, tokenizer, organism, rows, labels, page_slots, values, layout):
    state, events = build_history(organism, layout, values)
    width = organism.config.time_count
    device = next(organism.parameters()).device
    details = []
    for (key, question, label), relation, slot in zip(rows, labels, page_slots, strict=True):
        controls, selection = temporal_reference_controls(organism, state, key, REFERENCE_CLASSES[relation])
        result = dict(key=key, question=question, label=label, relation_prediction=relation,
                      page_prediction=slot, relation_reads=controls is not None, page_reads=slot != 6,
                      relation_selection=selection)
        if label == 7:
            details.append(result)
            continue
        version = -1 if label == 0 else 3 if label == 6 else label - 1
        expected = values[key][version]
        event = None if label == 0 else events[key][version]
        time_guess = selected_event(slot, event, width)
        resolved = selection.get('event_time')
        ids, modes, times = [torch.tensor([value], device=device)
                             for value in (key, int(event is not None), event or 0)]
        native_value = int(query(organism, state, ids, modes, times).argmax().item())
        responses = {}
        for name, active, target_event, memory in (('oracle', True, event, None),
                                                   ('page', slot != 6, time_guess, None),
                                                   ('relation', controls is not None, resolved, controls)):
            if not active:
                responses[name] = None
            elif target_event == event and 'oracle' in responses:
                responses[name] = responses['oracle']
            else:
                if memory is None:
                    memory = _memory_args(organism, state, {'key': key, 'event_time': target_event,
                                                           'intent': 'current' if target_event is None else 'past'})
                responses[name] = score(decoder, tokenizer, question, WORDS[expected], memory, 8)
        result.update(expected_value=WORDS[expected], expected_event=event, native_correct=native_value == expected,
                      page_event=time_guess, page_event_correct=slot != 6 and time_guess == event,
                      relation_event_correct=controls is not None and resolved == event, responses=responses)
        result.update({f'{name}_answer_correct': bool(row and row['exact_tokens']) for name, row in responses.items()})
        details.append(result)
    return details


def main(output, reader):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    metadata = read(reader.parent / 'result.json')
    reader_hash = sha(reader)
    if metadata['reader_sha256'] != reader_hash:
        raise ValueError('Reader provenance mismatch')
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, metadata['fraction'])
    decoder.reader.load_state_dict(torch.load(reader, map_location='cpu', weights_only=True)['state'])
    training, held = questions_for_training(), questions_for_evaluation()
    if {question for question, _ in training} & {question for _, question, _ in held}:
        raise ValueError('Training and held questions overlap')
    text = [question for question, _ in training] + [question for _, question, _ in held]
    features, masks = extract(decoder, tokenizer, text, batch_size=8, hidden_indices=FEATURE_INDICES,
                              last_logit_only=True)
    features = ordered_question(features, masks)
    train_x, held_x = features[:len(training)], features[len(training):]
    train_y = torch.tensor([label for _, label in training])
    page_labels = torch.tensor([0, 1, 2, 3, 4, 5, 4, 6])[train_y]
    semantic = fit(train_x, train_y, len(REFERENCE_CLASSES))
    physical = fit(train_x, page_labels, 7)
    with torch.inference_mode():
        learned = semantic(held_x).argmax(-1).tolist()
        direct = physical(held_x).argmax(-1).tolist()
    print('Held label predictions', list(zip([row[2] for row in held], learned, direct, strict=True)), flush=True)
    rng = random.Random(SEED)
    values = {key: rng.sample(range(len(WORDS)), 5) for key, _ in HELD_NAMES}
    swapped = {key: words[2:] + words[:2] for key, words in values.items()}
    outcomes = {}
    for name, layout, facts in (('aligned', ALIGNED, values), ('packed', PACKED, values),
                                ('packed_swapped', PACKED, swapped)):
        rows = evaluate(decoder, tokenizer, organism, held, learned, direct, facts, layout)
        outcomes[name] = {'summary': summarize(rows), 'rows': rows}
        print(name, outcomes[name]['summary'], flush=True)
    output.mkdir(parents=True)
    head_path = output / 'reference-head.pt'
    torch.save({'states': semantic.state_dict(), 'feature_indices': FEATURE_INDICES, 'classes': REFERENCE_CLASSES},
               head_path)
    write(output / 'result.json', {
        'format': 'spora-temporal-reference-audit-v1', 'seed': SEED, 'training_rows': len(training),
        'held_rows': len(held), 'source_sha256': sha(SOURCE), 'reader_sha256': reader_hash,
        'base_sha256': sha(MODEL / 'model.safetensors'), 'reference_head_sha256': sha(head_path),
        'outcomes': outcomes, 'seconds': time.perf_counter() - started,
        'limitations': ['Supplied entity key, synthetic Chinese questions, one relation, five supported ordinals.',
                        'Page classifier receives the actual within-page offset for historical targets.',
                        'Abstention score is measured at the memory-read gate only.'],
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.reader)
