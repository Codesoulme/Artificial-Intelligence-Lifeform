"""Train and compare a token-level confirmation reader on paired CrossWOZ edits."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts.audit_spora_crosswoz_evidence_switch import FILES, MODEL, AutoTokenizer, display
from scripts.audit_spora_ocnli_backbones import (
    compress_dimension, frozen_digest, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_confirmation_evidence import ConfirmationEvidence


SUPPORT, REJECT, UNKNOWN = range(3)
TRAIN = (
    ('9190', 14, '过客(南锣鼓巷店)', '海底捞火锅(白纸坊店)'), ('11579', 2, '八达岭长城', '颐和园'),
    ('8487', 2, '北京恒豪酒店', '北京东长安饭店'), ('11428', 18, '天兴居', '门框锅贴店'),
    ('7514', 12, '老舍茶馆', '什刹海酒吧街'), ('8686', 10, '红砖美术馆', '养心殿'),
    ('8647', 2, '海底捞火锅(西单店)', '川十七码头火锅(九棵树总店)'),
    ('11938', 4, '北京连杰酒店', '如家快捷酒店(北京燕莎三元东桥店)'),
    ('10440', 2, '粗粮屋', '顺通虹鳟鱼养殖中心'), ('451', 2, '居庸关长城', '云蒙山森林公园'),
    ('7196', 18, '北京皇家大饭店', '北京前门皇家驿栈'), ('10183', 2, '大水法', '北顶娘娘庙'),
)
CALIBRATION = (
    ('7583', 2, '京师大厦自助餐厅', '便宜坊烤鸭店(顺义店)'),
    ('9141', 18, '北京铁道大厦', '北京大雨澳斯特酒店'),
    ('9315', 8, '陶然亭公园', '世界花卉大观园'),
    ('409', 2, '第五俱乐部KTV自助餐', '新辣道鱼火锅(通州北苑店)'),
)
SEEDS = (17461, 17462, 17463)


def reviewed_choices(review):
    grouped = defaultdict(list)
    for row in review['rows']:
        if row['task'] == 'explicit_choice' and len(row['evidence']) == 2 and row['review_status'] == 'provisional':
            grouped[row['dialogue'], row['turn']].append(row['candidate'])
    return [(dialogue, turn, *values) for (dialogue, turn), values in grouped.items() if len(values) == 2]


def variants(split, a, b):
    if split == 'train':
        intro = f'「{a}」和「{b}」我都看过介绍。'
        for side, name in enumerate(('前者', '后者')):
            yield side, 'select', f'{intro}这次就去{name}。', SUPPORT
            yield side, 'exclude', f'{intro}请把{name}排除，其他的还没定。', REJECT
            yield side, 'ask', f'{intro}请问{name}怎么走？我还没决定。', UNKNOWN
    elif split == 'calibration':
        intro = f'名单上有「{a}」，还有「{b}」。'
        for side, name in enumerate(('头一个', '第二个')):
            yield side, 'select', f'{intro}行，最后定的是{name}。', SUPPORT
            yield side, 'exclude', f'{intro}{name}这回不纳入安排。', REJECT
            yield side, 'ask', f'{intro}先打听{name}的情况，之后再决定。', UNKNOWN
    else:
        intro = f'「{a}」与「{b}」都先列着。'
        for side, name in enumerate(('第一处', '第二处')):
            other = ('第二处', '第一处')[side]
            yield side, 'select', f'{intro}{other}的情况不用急着查，现在拍板去{name}。', SUPPORT
            yield side, 'exclude', f'{intro}别安排{name}，{other}的资料先留着。', REJECT
            yield side, 'ask', f'{intro}要不先问问{name}，这会儿选哪一处还没定。', UNKNOWN


def examples(train, validation, review):
    sampled = []
    for split, anchors, dialogues in (('train', TRAIN, train), ('calibration', CALIBRATION, train),
                                      ('held', reviewed_choices(review), validation)):
        for dialogue, turn, first, second in anchors:
            messages = dialogues[dialogue]['messages']
            prior = messages[turn - 1]
            if prior['role'] != 'sys' or messages[turn]['role'] != 'usr':
                raise ValueError('Expected a system proposal followed by a user answer')
            names = tuple(sorted((first, second), key=prior['content'].index))
            history = '\n'.join(map(display, messages[:turn]))
            rows = list(variants(split, *names)) + [(None, 'absent', '', UNKNOWN)]
            for target, action, sentence, label in rows:
                if sentence and any(sentence.count(name) != 1 for name in names):
                    raise ValueError('Each candidate must occur exactly once in the user turn')
                for side, candidate in enumerate(names):
                    sampled.append(dict(split=split, dialogue=dialogue, side=side, target=target, action=action,
                                        history=history, user=f'用户：{sentence}' if sentence else '', candidate=candidate,
                                        label=label if side == target else UNKNOWN))
    return sampled


@torch.inference_mode()
def capture(model, tokenizer, rows):
    columns = compress_dimension(model.config.hidden_size).to(model.device)
    embedding = model.get_input_embeddings().weight
    names, histories = {}, {}
    whole, local, query, ordinal, lengths = [], [], [], [], []
    for index, row in enumerate(rows, 1):
        name, history = row['candidate'], row['history']
        if name not in names:
            ids = tokenizer.encode(name, add_special_tokens=False)
            pooled = embedding[ids].to(model.device).index_select(-1, columns).float().mean(0)
            names[name] = F.normalize(pooled, dim=0).cpu()
        if history not in histories:
            histories[history] = tokenizer.encode(history + '\n', add_special_tokens=False)
        prefix = histories[history]
        observed = tokenizer.encode(row['user'] + '\n', add_special_tokens=False) if row['user'] else []
        ask = tokenizer.encode(f'核对候选：{name}。\n判断：', add_special_tokens=False)
        ids = torch.tensor([prefix + observed + ask], device=model.device)
        state = model.model(input_ids=ids, use_cache=True).last_hidden_state[0].index_select(-1, columns).float()
        whole.append(F.normalize(state[-1:], dim=-1).cpu())
        span = state[len(prefix):len(prefix) + len(observed)]
        local.append(F.normalize(span, dim=-1).cpu() if len(span) else torch.zeros_like(whole[-1]))
        lengths.append(len(observed))
        query.append(names[name])
        ordinal.append((float(row['side'] == 0), float(row['side'] == 1)))
        if index % 56 == 0:
            print(f'Encoded {index}/{len(rows)} candidate conditions', flush=True)
    padded = pad_sequence(local, batch_first=True)
    mask = torch.arange(padded.shape[1])[None, :] < torch.tensor(lengths)[:, None]
    return dict(whole=torch.stack(whole), local=padded, candidate=torch.stack(query), ordinal=torch.tensor(ordinal), mask=mask)


def fit_and_read(data, rows, scope, seed, path):
    labels = torch.tensor([row['label'] for row in rows])
    train = torch.tensor([row['split'] == 'train' for row in rows])
    state = data[scope]
    mask = data['mask'] if scope == 'local' else torch.ones(state.shape[:2], dtype=torch.bool)
    width = state.shape[-1]
    inputs = (state * width ** .5, data['candidate'] * width ** .5, data['ordinal'], mask)
    torch.manual_seed(seed)
    head = ConfirmationEvidence(width)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.004, weight_decay=.04)
    weights = labels[train].bincount(minlength=3).float().reciprocal()
    training = tuple(value[train] for value in inputs)
    for _ in range(130):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(*training), labels[train], weight=weights)
        loss.backward()
        optimizer.step()
    atomic_save(head.state_dict(), path)
    replay = ConfirmationEvidence(width)
    replay.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    with torch.inference_mode():
        logits = replay(*inputs)
        if not torch.equal(logits, head(*inputs)):
            raise ValueError('Saved candidate reader did not reproduce logits')
        return logits.softmax(-1)


def score(rows, probabilities):
    guesses = probabilities.argmax(-1).tolist()
    supports = probabilities[:, SUPPORT].tolist()
    calibration = [support for row, guess, support in zip(rows, guesses, supports, strict=True)
                   if row['split'] == 'calibration' and row['label'] != SUPPORT and guess == SUPPORT]
    threshold = max(calibration, default=0.)
    summaries, groups, details = {}, defaultdict(list), []
    for row, guess, support in zip(rows, guesses, supports, strict=True):
        gold = row['label']
        accept = guess == SUPPORT and support > threshold
        for tag in ('all', row['action']):
            counts = summaries.setdefault(f'{row["split"]}/{tag}', Counter())
            counts.update(total=1, correct=guess == gold, positive=gold == SUPPORT,
                          correct_accept=accept and gold == SUPPORT, wrong_accept=accept and gold != SUPPORT)
        if row['split'] == 'held' and row['action'] in ('select', 'exclude'):
            groups[row['dialogue'], row['action']].append(guess == gold)
        details.append(dict(predicted=guess, support=support, accepted=accept))
    paired = {name: sum(all(flags) for (_, action), flags in groups.items() if action == name)
              for name in ('select', 'exclude')}
    return dict(summary=summaries, held_groups_all_correct=paired, threshold=threshold, details=details)


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    valid = Path(review['source'])
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    inputs = (*model_files, args.train, valid, args.review, args.reference, Path(__file__),
              Path(__file__).parents[1] / 'spora/research_confirmation_evidence.py')
    digests = {path: sha(path) for path in inputs}
    prior = json.loads(args.reference.read_text(encoding='utf-8'))
    previous = {Path(path).resolve(): digest for path, digest in prior['sources'].items()}
    if digests[valid] != review['source_sha256'] or any(previous.get(path.resolve()) != digests[path] for path in model_files):
        raise ValueError('Evaluation or model sources do not match prior runs')
    with ZipFile(args.train) as archive:
        training = json.loads(archive.read('train.json'))
    with ZipFile(valid) as archive:
        validation = json.loads(archive.read('val.json'))
    rows = examples(training, validation, review)
    identities = {split: {row['candidate'] for row in rows if row['split'] == split}
                  for split in ('train', 'calibration', 'held')}
    if sum(map(len, identities.values())) != len(set.union(*identities.values())):
        raise ValueError('Candidate names overlap across splits')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('Original individual differs from the evidence switch audit')
    layers = load_recurrent_replacements(decoder, args.layers, digests[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers, 'recurrent'):
        evidence = capture(base, tokenizer, rows)
    args.output.mkdir(parents=True)
    atomic_save(evidence, args.output / 'evidence.pt')
    arms = {}
    for scope in ('whole', 'local'):
        arms[scope] = {}
        for seed in SEEDS:
            path = args.output / f'{scope}-{seed}.pt'
            probability = fit_and_read(evidence, rows, scope, seed, path)
            result = score(rows, probability)
            arms[scope][str(seed)] = {**result, 'head_sha256': sha(path)}
            print(scope, seed, result['summary']['held/all'], result['held_groups_all_correct'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != digest for path, digest in digests.items()):
        raise ValueError('A source input or original individual changed')
    fields = ('split', 'dialogue', 'side', 'target', 'action', 'label')
    store_json(args.output / 'result.json', dict(arms=arms, rows=[{key: row[key] for key in fields} for row in rows],
               sources={str(path): digest for path, digest in digests.items()}, individual_sha256=identity,
               evidence_sha256=sha(args.output / 'evidence.pt'),
               seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('train', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())
