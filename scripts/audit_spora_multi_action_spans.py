"""Train token action spans and compare matched name-invariance supervision."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts.audit_spora_confirmation_evidence import TRAIN
from scripts.audit_spora_crosswoz_same_type_binding import examples
from scripts.audit_spora_ocnli_backbones import (
    FILES, MODEL, SEEDS, AutoTokenizer, compress_dimension, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.audit_spora_reference_and_abstention import action_examples
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_action_spans import ActionSpan, UserActionSpans, action_probabilities, decode_labels, encode_labels
from spora.research_clause_actions import named_sources


FORMS = {
    'train': (
        (('ask', '麻烦查查看{a}的情况'), ('choose', '这回确定采用{b}')),
        (('choose', '那就去{a}'), ('uncommitted', '{b}先保留着以后再决定')),
        (('reject', '{a}这回不考虑了'), ('ask', '能帮忙看看{b}的价钱吗')),
        (('uncommitted', '{a}的安排我还在考虑'), ('choose', '我已经决定去{b}')),
    ),
    'held': (
        (('ask', '我想了解一下{a}如何收费'), ('choose', '本次安排我选{b}')),
        (('choose', '已经拍板去{a}'), ('uncommitted', '{b}目前只在备选名单里')),
        (('reject', '麻烦别把{a}安排进去'), ('ask', '{b}离地铁有多远呢')),
        (('uncommitted', '要不要去{a}我还没想好'), ('choose', '现在可以落实的是{b}')),
    ),
    'calibration': (
        (('ask', '先查查{a}的费用'), ('choose', '最终定的是{b}')),
        (('choose', '我打算采用{a}'), ('uncommitted', '{b}先不作决定')),
        (('reject', '{a}从清单撤下来'), ('ask', '{b}还有名额吗')),
        (('uncommitted', '{a}这边我晚点回复'), ('choose', '先把{b}定下来')),
    ),
}


def paired_rows(split, pairs):
    out = []
    for number, names in enumerate(pairs):
        for form, items in enumerate(FORMS[split]):
            for order in (names, names[::-1]):
                prefix = '这两个我都听到了。' if form % 2 else ''
                text, spans, targets = prefix, [], []
                for side, (act, template) in enumerate(items):
                    phrase = template.format(a=order[0], b=order[1])
                    spans.append(ActionSpan(act, len(text), len(text)+len(phrase)))
                    text += phrase + ('，' if side == 0 else '。')
                    targets.append(names.index(order[side]))
                out.append(dict(split=split, group=f'{split}/{number}/{form}', text=text,
                                spans=spans, targets=targets, candidates=list(enumerate(names))))
    return out


def review_rows(path):
    review = json.loads(path.read_text(encoding='utf-8-sig'))
    decoded, source_hashes = {}, {}
    for part, info in review['sources'].items():
        source = Path(info['path'])
        source_hashes[source] = sha(source)
        if source_hashes[source] != info['sha256']:
            raise ValueError('Natural review used a different corpus')
        with ZipFile(source) as bundle:
            decoded[part] = json.loads(bundle.read(f'{part}.json'))
    maps = {'ask_to_compare':'ask', 'ask_vehicle_details':'ask'}
    rows, skipped = [], 0
    for item in review['rows']:
        text = decoded[item['part']][item['dialogue']]['messages'][item['turn']]['content']
        spans = []
        for label in item['spans']:
            act = maps.get(label['act'], label['act'])
            if act not in {'ask','choose','reject','uncommitted'}:
                skipped += 1
                continue
            spans.append(ActionSpan(act, label['start'], label['end']))
        rows.append(dict(split='natural', group=f'{item["part"]}/{item["dialogue"]}/{item["turn"]}',
                         text=text, spans=spans, targets=[], candidates=[]))
    return rows, source_hashes, skipped


@torch.inference_mode()
def capture(base, tokenizer, rows):
    columns = compress_dimension(base.config.hidden_size).to(base.device)
    prefix = '用户：'
    limit = getattr(base.model.rotary_emb, 'max_position', None)
    data, positions = [], []
    for index,row in enumerate(rows,1):
        encoded = tokenizer(prefix + row['text'], add_special_tokens=False, return_offsets_mapping=True,
                            return_tensors='pt')
        tokens = encoded['input_ids']
        if limit is not None and tokens.shape[-1] > limit:
            raise ValueError('Action span input exceeded the loaded position table')
        offsets = encoded['offset_mapping'][0].tolist()
        indices = [i for i,(_,end) in enumerate(offsets) if end > len(prefix)]
        features = base.model(input_ids=tokens.to(base.device), use_cache=True).last_hidden_state[0]
        data.append(F.normalize(features[indices].index_select(-1,columns).float(), dim=-1).cpu())
        positions.append([(max(0, offsets[i][0]-len(prefix)), offsets[i][1]-len(prefix)) for i in indices])
        if index % 40 == 0:
            print(f'Encoded {index}/{len(rows)} user turns', flush=True)
    padded = pad_sequence(data, batch_first=True)
    present = torch.arange(padded.shape[1])[None,:] < torch.tensor([len(x) for x in data])[:,None]
    return padded, present, positions


def fit(rows, features, present, positions, seed, pair_weight, path):
    indices = [i for i,row in enumerate(rows) if row['split'] in ('train','natural_train')]
    labels, by_pair = [], defaultdict(list)
    # Masks are normalized within the corresponding semantic ranges, regardless of name token count.
    groups = torch.zeros(len(indices), 2, features.shape[1])
    for index,i in enumerate(indices):
        labels_i, groups_i = encode_labels(positions[i], rows[i]['spans'])
        labels.append(torch.tensor(labels_i))
        if rows[i]['split'] == 'train':
            by_pair[rows[i]['group']].append(index)
            for slot, span in enumerate(groups_i):
                groups[index, slot, list(span)] = 1 / len(span)
    left,right = torch.tensor(list(by_pair.values())).unbind(-1)
    label = pad_sequence(labels, batch_first=True, padding_value=-100)
    label = F.pad(label, (0, features.shape[1]-label.shape[1]), value=-100)
    weights = label[label >= 0].bincount(minlength=9).float().clamp_min(1).rsqrt()
    torch.manual_seed(seed)
    head = UserActionSpans(features.shape[-1])
    opt = torch.optim.AdamW(head.parameters(), lr=.004, weight_decay=.04)
    x, mask = features[indices], present[indices]
    for _ in range(110):
        opt.zero_grad(set_to_none=True)
        logits = head(x,mask)
        loss = F.cross_entropy(logits.flatten(0,1), label.flatten(), weight=weights, ignore_index=-100)
        if pair_weight:
            means = groups @ action_probabilities(logits.softmax(-1))
            loss = loss + pair_weight * F.mse_loss(means[left], means[right])
        loss.backward()
        opt.step()
    atomic_save(head.state_dict(),path)
    replay = UserActionSpans(features.shape[-1])
    replay.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    with torch.inference_mode():
        output = replay(features,present)
        if not torch.equal(output,head(features,present)):
            raise ValueError('Saved span head changed logits')
        return output.softmax(-1)


def intersection(a,b):
    return max(0,min(a.end,b.end)-max(a.start,b.start)) / (max(a.end,b.end)-min(a.start,b.start))


def score(rows, positions, predictions):
    decoded = [decode_labels(tags[:len(offsets)], offsets) for offsets,tags in
               zip(positions, predictions.argmax(-1).tolist(), strict=True)]
    return score_decoded(rows, decoded)


def score_decoded(rows, decoded, *, splits=('held','natural')):
    totals, out, paired = {}, [], defaultdict(list)
    for row,inferred in zip(rows,decoded,strict=True):
        if row['split'] not in splits:
            continue
        actual = []
        for span in inferred:
            hits = named_sources(row['text'][span.start:span.end], row['candidates'])
            source = next(iter(hits)) if len(hits) == 1 else None
            actual.append({**asdict(span), 'source': source})
        available = set(range(len(inferred)))
        recovered = boundaries = bound = 0
        for i,gold in enumerate(row['spans']):
            matching = [j for j in sorted(available) if inferred[j].action == gold.action
                        and intersection(inferred[j],gold) >= .5]
            if matching:
                j = max(matching,key=lambda key: intersection(inferred[key],gold))
                available.remove(j)
                recovered += 1
                boundaries += inferred[j] == gold
                bound += bool(row['targets']) and actual[j]['source'] == row['targets'][i]
        exact = bound == len(row['spans']) == len(inferred) if row['targets'] else recovered == len(row['spans']) == len(inferred)
        totals.setdefault(row['split'],Counter()).update(turns=1, expected=len(row['spans']), emitted=len(inferred),
            recovered=recovered, boundaries=boundaries, bound=bound, complete=exact)
        if row['split'] == 'held':
            paired[row['group']].append(exact)
        out.append(dict(group=row['group'], expected=[asdict(span) for span in row['spans']],
                        targets=row['targets'], observed=actual, complete=exact))
    return dict(summary=totals, paired_complete=sum(all(flags) for flags in paired.values()), paired_total=len(paired), details=out)


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    archive = Path(review['source'])
    previous = json.loads(args.previous.read_text(encoding='utf-8'))
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt','comparison.json')))
    natural, archives, skipped = review_rows(args.spans)
    files = (*weights,args.review,archive,args.durec,args.spans,args.previous,Path(__file__),
             Path(__file__).parents[1] / 'spora/research_action_spans.py')
    digests = {**archives, **{path:sha(path) for path in files}}
    known = {Path(path).resolve(): digest for path,digest in previous['sources'].items()}
    if digests[archive] != review['source_sha256'] or any(known.get(path.resolve()) != digests[path] for path in (*weights,args.durec)):
        raise ValueError('Model and corpus sources must match verified audits')
    with ZipFile(archive) as bundle:
        context = examples(review,json.loads(bundle.read(review['member'])))
    held = [tuple(item['title'] for item in row['candidates']) for row in context if row['tag'] == 'older'][:6]
    train = [(left,right) for _,_,left,right in TRAIN[:8]]
    if {x for pair in held for x in pair} & {x for pair in train for x in pair}:
        raise ValueError('Candidate names overlap across training and held examples')
    rows = paired_rows('train',train) + paired_rows('held',held)
    with ZipFile(args.durec) as bundle:
        for item in action_examples(bundle):
            if item['split'] == 'train':
                text = item['user']
                rows.append(dict(split='natural_train',group=f'durec/{item["line"]}',text=text,
                                 spans=[ActionSpan(item['act'],0,len(text))],targets=[],candidates=[]))
    rows += natural
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism,runtime.state)
    if identity != previous['individual_sha256']:
        raise ValueError('Original individual differs from the previous audit')
    layers = load_recurrent_replacements(decoder,args.layers,digests[args.checkpoint])
    if tuple(layers) != (19,22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers,'recurrent'):
        features,present,positions = capture(model,tokenizer,rows)
    args.output.mkdir(parents=True)
    arms, manifest = {}, {}
    for name,pair_weight in (('unpaired_loss',0.),('name_consistency',1.)):
        probabilities = []
        for seed in SEEDS:
            path = args.output / f'{name}-{seed}.pt'
            probabilities.append(fit(rows,features,present,positions,seed,pair_weight,path))
            manifest[path.name] = sha(path)
        arms[name] = score(rows,positions,torch.stack(probabilities).mean(0))
        print(name,arms[name]['summary'],arms[name]['paired_complete'],flush=True)
    if identity != frozen_digest(runtime.organism,runtime.state) or any(sha(path) != value for path,value in digests.items()):
        raise ValueError('A source or original individual changed')
    store_json(args.output / 'result.json',dict(arms=arms,unsupported_natural_spans=skipped,heads=manifest,
               row_counts=Counter(row['split'] for row in rows), sources={str(path):value for path,value in digests.items()},
               individual_sha256=identity, seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint','review','durec','spans','previous','output'):
        parser.add_argument(argument,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
