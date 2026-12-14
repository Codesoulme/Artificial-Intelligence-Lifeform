"""Read multiple source-bound actions from each current user turn."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_confirmation_evidence import TRAIN
from scripts.audit_spora_crosswoz_same_type_binding import examples
from scripts.audit_spora_reference_and_abstention import LABELS, action_examples
from scripts.audit_spora_ocnli_backbones import (
    FILES, MODEL, SEEDS, AutoTokenizer, compress_dimension, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_clause_actions import bind_clauses, clauses, compact_name


TRAIN_HASH = 'b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8'
CHOICE = re.compile(r'就(?:去|选|住|定)|我(?:就)?选择')
INQUIRY = re.compile(r'在哪|多少|有吗|能到|有么|评分|时间|知道|可不可以|是否|什么')
EXTRA = {
    'ask': ('我想向你确认这个地方的门票和开放时间。', '从那家出发坐地铁能到机场吗？',
            '能帮我查看营业状态吗？', '麻烦先问一下这个房型还有没有空位。',
            '我只是想打听这附近有没有停车场。', '可以帮我查一下这家的费率吗？'),
    'uncommitted': ('临时搁一搁，我还得同伙伴商量。', '没有答应预订，比较完再回你。',
                    '这事我们暂时没有结果，等会儿再谈。', '两处先留着，我并没敲定住处。',
                    '我目前只是在看备选，决定等明天。', '先别作安排，我还要想想。'),
    'reject': ('这一处我不考虑，先从名单划掉。', '我不接受刚说的住宿安排。',
               '请把这个选项撤下来。', '这个地点已经排除了。'),
}


def training_examples(source):
    choices = []
    for dialogue, turn, _, _ in TRAIN:
        text = source[dialogue]['messages'][turn]['content']
        parts = re.split(r'[，。！？；]', text)
        decisive = [part.strip() for part in parts if CHOICE.search(part)]
        if decisive:
            choices.append((decisive[0], 'choose'))
    queries = []
    for dialogue, record in source.items():
        if any(dialogue == first for first, *_ in TRAIN):
            continue
        for turn, msg in enumerate(record['messages']):
            text = msg['content'].strip()
            if (msg['role'] == 'usr' and turn > 0 and len(text) < 75 and INQUIRY.search(text)
                    and not CHOICE.search(text) and any(act[0] == 'Request' for act in msg['dialog_act'])):
                key = sha256(f'clause-acts-v1/{dialogue}/{turn}'.encode()).hexdigest()
                queries.append((key, text, 'ask'))
                break
    return choices + [entry[1:] for entry in sorted(queries)[:18]] + [
        (text, act) for act, phrases in EXTRA.items() for text in phrases]


def gold(row):
    target = row['source']
    result = {(row['act'], target)}
    if row['tag'] == 'mixed':
        result.add(('ask', next(candidate['source_turn'] for candidate in row['candidates']
                                if candidate['source_turn'] != target)))
    elif row['act'] == 'choose' and row['tag'] in ('older', 'recent'):
        result.add(('ask', target))
    return result


@torch.inference_mode()
def capture(model, tokenizer, texts):
    columns = compress_dimension(model.config.hidden_size).to(model.device)
    limit = getattr(model.model.rotary_emb, 'max_position', None)
    outputs = []
    for index,text in enumerate(texts, 1):
        prompt = f'用户：{text}\n用户此轮的态度：'
        tokens = tokenizer.encode(prompt, return_tensors='pt', add_special_tokens=False)
        if limit is not None and tokens.shape[-1] > limit:
            raise ValueError(f'Clause audit input is longer than the position table ({limit})')
        state = model.model(input_ids=tokens.to(model.device), use_cache=True).last_hidden_state[0, -1]
        outputs.append(F.normalize(state.index_select(0, columns).float(), dim=-1).cpu() * len(columns) ** .5)
        if index % 40 == 0:
            print(f'Encoded {index}/{len(texts)} clauses and original utterances', flush=True)
    return dict(zip(texts, outputs, strict=True))


def adapt(path, training, vectors, seed, output):
    torch.manual_seed(seed)
    width = next(iter(vectors.values())).shape[-1]
    old = nn.Linear(width, len(LABELS))
    state = torch.load(path, map_location='cpu', weights_only=True)
    old.load_state_dict(state)
    new = nn.Linear(width, len(LABELS))
    new.load_state_dict(state)
    inputs = torch.stack([vectors[text] for text, _ in training])
    labels = torch.tensor([LABELS.index(label) for _, label in training])
    weights = labels.bincount(minlength=len(LABELS)).float().reciprocal()
    optimizer = torch.optim.AdamW(new.parameters(), lr=.004, weight_decay=.04)
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(new(inputs), labels, weight=weights).backward()
        optimizer.step()
    atomic_save(new.state_dict(), output)
    replay = nn.Linear(width, len(LABELS))
    replay.load_state_dict(torch.load(output, map_location='cpu', weights_only=True))
    with torch.inference_mode():
        matrix = torch.stack(tuple(vectors.values()))
        logits = replay(matrix)
        if not torch.equal(logits, new(matrix)):
            raise ValueError('Saved clause head changed its decisions')
        return (dict(zip(vectors, old(matrix).softmax(-1), strict=True)),
                dict(zip(vectors, logits.softmax(-1), strict=True)))


def predict(text, probabilities):
    return LABELS[int(torch.stack([view[text] for view in probabilities]).mean(0).argmax())]


def evaluate(rows, probabilities, *, segmented, action_view=None):
    summaries, details = {}, []
    for row in rows:
        text = row['user']
        parts = clauses(text) if segmented else [(0, len(text), text)]
        acts = [predict(part if action_view is None else action_view(row, part), probabilities) for _, _, part in parts]
        sources = [(item['source_turn'], item['title']) for item in row['candidates']]
        records = bind_clauses(text, parts, acts, sources)
        predicted = {(value['action'], value['source']) for value in records}
        expected = gold(row)
        proposed = {source for action,source in predicted if action == 'choose' and source is not None}
        required = {source for action,source in expected if action == 'choose'}
        for label in ('all', row['tag']):
            group = summaries.setdefault(label, Counter())
            group.update(total=1, exact=predicted == expected, expected=len(expected), correct_pairs=len(expected & predicted),
                         correct_choose=len(proposed & required), false_choose=len(proposed - required),
                         unresolved_choose=('choose', None) in predicted)
        details.append(dict(line=row['line'], turn=row['turn'], tag=row['tag'],
                            expected=sorted(expected, key=str), observed=records))
    return dict(summary=summaries, details=details)


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    archive = Path(review['source'])
    previous = args.heads / 'result.json'
    reference = json.loads(previous.read_text(encoding='utf-8'))
    heads = [args.heads / f'action-{seed}.pt' for seed in SEEDS]
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    files = (*weights, *heads, args.review, archive, args.train, args.durec, previous, Path(__file__),
             Path(__file__).parents[1] / 'spora/research_clause_actions.py',
             Path(__file__).with_name('audit_spora_crosswoz_same_type_binding.py'),
             Path(__file__).with_name('audit_spora_confirmation_evidence.py'),
             Path(__file__).with_name('audit_spora_reference_and_abstention.py'))
    digests = {path: sha(path) for path in files}
    known = {Path(path).resolve(): digest for path,digest in reference['sources'].items()}
    if (digests[archive] != review['source_sha256'] or digests[args.train] != TRAIN_HASH
            or any(known.get(path.resolve()) != digests[path] for path in (*weights, args.durec))):
        raise ValueError('Model or corpus differs from its pinned source')
    if any(digests[path] != reference['action'][str(seed)]['sha256'] for seed,path in zip(SEEDS, heads, strict=True)):
        raise ValueError('Previous action head changed')
    with ZipFile(archive) as bundle:
        rows = examples(review, json.loads(bundle.read(review['member'])))
    with ZipFile(args.train) as bundle:
        extra = training_examples(json.loads(bundle.read('train.json')))
    with ZipFile(args.durec) as bundle:
        original = action_examples(bundle)
    inputs = {compact_name(text) for row in rows for text in [row['user'], *(part for _,_,part in clauses(row['user']))]}
    extra = [(text,label) for text,label in extra if compact_name(text) not in inputs]
    training = [(row['user'], row['act']) for row in original if row['split'] == 'train'] + extra
    regressions = [(row['user'], row['act']) for row in original if row['split'] in ('dev', 'contrast')]
    texts = list(dict.fromkeys([text for text,_ in (*training,*regressions)] +
                               [text for row in rows for text in [row['user'], *(part for _,_,part in clauses(row['user']))]]))

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != reference['individual_sha256']:
        raise ValueError('Expected the audited individual')
    layers = load_recurrent_replacements(decoder, args.layers, digests[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers, 'recurrent'):
        vectors = capture(model, tokenizer, texts)
    args.output.mkdir()
    old, tuned, saved = [], [], {}
    for seed,path in zip(SEEDS, heads, strict=True):
        destination = args.output / f'action-{seed}.pt'
        before, after = adapt(path, training, vectors, seed, destination)
        old.append(before)
        tuned.append(after)
        saved[destination.name] = sha(destination)
    arms, regression_scores = {}, {}
    for scope,probability in (('old', old), ('adapted', tuned)):
        regression_scores[scope] = sum(predict(text, probability) == label for text,label in regressions)
        for unit in ('whole', 'clause'):
            name = f'{scope}-{unit}'
            arms[name] = evaluate(rows, probability, segmented=unit == 'clause')
            print(name, arms[name]['summary']['all'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != digest for path,digest in digests.items()):
        raise ValueError('A source input or original individual changed')
    store_json(args.output / 'result.json', dict(arms=arms, regression=regression_scores, regression_total=len(regressions),
               training_count=Counter(label for _,label in training), domain_adaptation_count=Counter(label for _,label in extra),
               heads=saved, sources={str(path): digest for path,digest in digests.items()}, individual_sha256=identity,
               seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'review', 'train', 'durec', 'heads', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())
