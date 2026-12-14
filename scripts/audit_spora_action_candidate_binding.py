"""Train and evaluate separate evidence and candidate binding on frozen SPORA states."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts.audit_spora_natural_choice_pairs import (
    FILES, MODEL, SEEDS, TEST_HASH, AutoTokenizer, capture, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, readings, sha, torch, using,
    reviewed_rows,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_action_candidate_binding import CandidateActionBinding
from spora.research_action_segment_scorer import ActionSegmentScorer


ARCHIVE_HASHES = {
    'train': 'b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8',
    'val': 'b2b717990f6f0a1c98daaf5dc465e61d42f7de69c0d31e88e674275b1f34c94c',
    'test': TEST_HASH,
}
NATURAL = {
    'train': (
        ('9190', 14, '那就去过客(南锣鼓巷店)好了'),
        ('9520', 6, '那我就去老北京涮肉好了'),
        ('10467', 14, '那就去养心殿好了'), ('10643', 8, '那我选择住北京万方苑国际酒店'),
        ('7914', 4, '那我选择北京鹏润国际大酒店吧'), ('11107', 2, '就去老舍茶馆吧'),
        ('9246', 2, '那我就去汉庭酒店(北京昌平政府街店)住宿吧'),
        ('10902', 8, '就去雍和宫吧'), ('7548', 2, '那我就去保和殿看看吧'),
        ('6005', 8, '我选择那家小馆(永安里店)'), ('126', 2, '就去北京裕龙国际酒店吧'),
        ('9818', 2, '就去青龙山旅游区吧'), ('11334', 26, '那就去恭王府看看吧'),
        ('11041', 2, '就去日昌餐馆(北海总店)好了'),
        ('7655', 6, ''), ('11781', 6, ''), ('4618', 2, ''), ('9749', 2, ''),
        ('141', 6, ''), ('2030', 8, ''), ('2227', 8, ''), ('1863', 2, ''),
        ('1636', 8, ''), ('11959', 6, ''), ('327', 8, ''), ('167', 2, ''),
        ('5288', 4, ''), ('9256', 10, ''), ('10109', 10, ''), ('10978', 14, ''),
    ),
    'val': (
        ('10889', 2, '就去天安门广场吧'), ('9707', 6, '那就去北京伯豪瑞廷酒店好了'),
        ('2784', 2, '就去北京康莱德酒店吧'), ('5544', 2, '就去八达岭长城吧'),
        ('12331', 2, '就去北京鑫海锦江大酒店住'),
        ('3408', 2, '就选北京植物园了'), ('10841', 2, '就去旺顺阁鱼头泡饼店(魏公村店)好了'),
        ('12175', 2, ''), ('7518', 2, ''), ('9568', 2, ''), ('23', 2, ''),
        ('9585', 12, ''), ('12140', 12, ''), ('8744', 20, ''),
    ),
    'test': (
        ('11829', 8, '我就去金茂北京威斯汀大饭店就行'),
        ('8721', 2, '就去便宜坊烤鸭(鲜鱼口店)'), ('1995', 10, '那我就去回音壁吧'),
        ('9288', 12, '就去人民大会堂吧'), ('11293', 12, '就去中国美术馆玩了'),
        ('9377', 8, '就去圆明园好了'), ('10387', 2, '那就去蝎王府羊蝎子(兴华大街店)吧'),
        ('6938', 8, '就去姚记炒肝店（鼓楼店）吧'), ('8418', 8, '我选择去和颐酒店北京天坛店'),
        ('10038', 8, '那就去国子监转转好了'), ('8701', 4, '就去神仙院吧'),
        ('5843', 2, '就去北京万斯酒店住了'), ('4666', 2, ''), ('12141', 14, ''),
        ('7383', 2, ''), ('3472', 14, ''), ('11245', 6, ''), ('6675', 2, ''),
        ('3878', 2, ''), ('7951', 2, ''), ('4157', 10, ''), ('9128', 2, ''),
        ('10091', 10, ''), ('6877', 22, ''), ('8340', 20, ''), ('132', 16, ''),
    ),
}
BRANCHES = {
    'train': (
        ('素木宾馆(西条巷店)', '素木宾馆(北星桥店)'),
        ('青梨茶坊（松荫街店）', '青梨茶坊（杏花里店）'),
        ('绒棉旅社(东小门店)', '绒棉旅社(暖池店)'),
        ('平石酒楼（陆园店）', '平石酒楼（墙角店）'),
        ('风灯书馆(长桥路店)', '风灯书馆(南院店)'),
        ('豆谷餐室(蒲叶街店)', '豆谷餐室(浅水湾店)'),
    ),
    'val': (
        ('夕月客舍(横堤店)', '夕月客舍(细柳路店)'),
        ('芦芽食堂（西砚台店）', '芦芽食堂（冷钟店）'),
    ),
    'contrast': (
        ('金字饭馆(槐北店)', '金字饭馆(睡莲巷店)'),
        ('重云宾馆（古页路店）', '重云宾馆（轻云街店）'),
        ('桐纹餐厅(芦花码头店)', '桐纹餐厅(素米广场店)'),
        ('迟雪书屋（长夏街店）', '迟雪书屋（枫树林店）'),
    ),
}
TRAIN_FORMS = (
    ('{a}我去过了，就去{b}吧，它几点关门？', '就去{b}吧', 1),
    ('我想去{a}，但今天我选{b}，你查下地址。', '但今天我选{b}', 1),
    ('那我就住{a}吧，再问问{b}有没有早餐？', '那我就住{a}吧', 0),
    ('我选{a}，{b}那家我也去过。', '我选{a}', 0),
    ('{a}挺好的，你知道{b}多少钱吗？', '', -1),
    ('我想去{a}看看，也想问一问{b}的地址。', '', -1),
    ('{a}我去过了，{b}我还在考虑。', '', -1),
    ('可不可以就去{a}？你觉得{b}怎么样？', '', -1),
    ('要是{a}没房了我就去{b}，先别定。', '', -1),
    ('先问{a}离我多远，今天决定就去{b}。', '今天决定就去{b}', 1),
)
HELD_FORMS = (
    ('我以前在{a}住过，这次我们定{b}就好，请问能停车吗？', '这次我们定{b}就好', 1),
    ('先替我看看{a}的电话吧，我现在只确定去{b}。', '我现在只确定去{b}', 1),
    ('我听说{a}条件不错，不过最终还是选{b}，早饭多少钱？', '不过最终还是选{b}', 1),
    ('{a}上回去过，{b}也想去一趟，不过还没定。', '', -1),
    ('要不先查查{a}和{b}的地址再说？', '', -1),
    ('我可以改选{a}吗？想先看下{b}的价格。', '', -1),
)


def row(part, label, text, names, phrase, chosen):
    mentions = sorted((match.start(), match.end(), name)
                      for name in names for match in re.finditer(re.escape(name), text))
    if not mentions:
        raise ValueError(f'{label}: no named candidate')
    breaks = [(m.start(), m.end()) for m in re.finditer(r'[，。！？；!?;]+', text)
              if not any(start <= m.start() < end for start, end, _ in mentions)]
    clauses = [(start, end) for start, end in zip(
        [0, *(end for _, end in breaks)], [*(start for start, _ in breaks), len(text)], strict=True
    ) if text[start:end].strip()]
    gold = None
    if chosen is not None:
        if text.count(phrase) != 1:
            raise ValueError(f'{label}: reviewed evidence moved')
        start = text.index(phrase)
        clause, = (i for i, (left, right) in enumerate(clauses) if left <= start < right)
        if not any(left >= clauses[clause][0] and right <= clauses[clause][1] and name == chosen
                   for left, right, name in mentions):
            raise ValueError(f'{label}: choice does not contain target in same clause')
        gold = clause, chosen, start, start+len(phrase)
    return dict(text=text, split=part, label=label, mentions=mentions, clauses=clauses, gold=gold)


def collect(directory):
    archives = {part: directory / f'{part}.json.zip' for part in ARCHIVE_HASHES}
    rows = []
    for part, archive in archives.items():
        if sha(archive) != ARCHIVE_HASHES[part]:
            raise ValueError(f'Unexpected {part} archive')
        with ZipFile(archive) as group:
            docs = json.loads(group.read(f'{part}.json'))
        for document, index, phrase in NATURAL[part]:
            messages = docs[document]['messages']
            message = messages[index]
            if message['role'] != 'usr':
                raise ValueError('Reviewed evidence must come from the user')
            text = message['content']
            earlier = [previous for previous in messages[:index] if previous['role'] == 'sys']
            known = {value for previous in earlier for _, _, field, value in previous['dialog_act']
                     if field == '名称' and value and value in text}
            known.update(value for _, _, field, value in message['dialog_act']
                         if field == '名称' and value and value in text
                         and any(value in previous['content'] for previous in earlier))
            known = {name for name in known if not any(name != full and name in full for full in known)}
            chosen = [name for name in known if name in phrase]
            if phrase and len(chosen) != 1:
                raise ValueError(f'{part}/{document}/{index}: choice no longer names a unique known option')
            rows.append(row(part, f'{part}/{document}/{index}', text, known, phrase,
                            chosen[0] if phrase else None))
    replay = reviewed_rows(archives['test'])
    if {item['dialogue'] for item in replay} & {doc for doc, _, _ in NATURAL['test']}:
        raise ValueError('Fresh test dialogue has already been used in the same-name evaluation')
    for item in replay:
        gold = item['gold']
        phrase = item['text'][gold.start:gold.end] if gold else ''
        rows.append(row('replay', f'replay/{item["dialogue"]}/{item["turn"]}', item['text'],
                        [item['name']], phrase, item['name'] if gold else None))
    for part, branch_pairs in BRANCHES.items():
        forms = TRAIN_FORMS if part == 'train' else HELD_FORMS
        for j, pair in enumerate(branch_pairs):
            for order, (a, b) in enumerate((pair, pair[::-1])):
                if part == 'val' and order:
                    continue
                for k, (form, phrase, choice) in enumerate(forms):
                    rows.append(row(part, f'{part}/template/{j}/{order}/{k}', form.format(a=a, b=b),
                                    pair, phrase.format(a=a, b=b), (a, b)[choice] if choice >= 0 else None))
    if len({item['text'] for item in rows}) != len(rows):
        raise ValueError('A user utterance is duplicated')
    return rows, archives


def pack(rows, features, offsets):
    clause_vectors, mention_vectors = [], []
    length = len(rows)
    max_clauses = max(len(item['clauses']) for item in rows)
    max_mentions = max(len(item['mentions']) for item in rows)
    relation = torch.zeros(length, max_clauses, max_mentions, 2)
    active_clause = torch.zeros(length, max_clauses, dtype=torch.bool)
    active_mention = torch.zeros(length, max_mentions, dtype=torch.bool)
    evidence = torch.zeros_like(active_clause)
    links = torch.zeros(length, max_clauses, max_mentions, dtype=torch.bool)
    joint = torch.zeros_like(links)
    for i, (item, tokens, token_offsets) in enumerate(zip(rows, features, offsets, strict=True)):
        intervals = item['clauses'] + [(start, end) for start, end, _ in item['mentions']]
        vectors = []
        for start, end in intervals:
            positions = [j for j, (left, right) in enumerate(token_offsets) if left < end and right > start]
            if not positions:
                raise ValueError(f'{item["label"]}: interval does not cover any input token')
            state = tokens[positions]
            vectors.append(torch.cat((state.mean(dim=0), state[-1])))
        count = len(item['clauses'])
        clause_vectors.append(torch.stack(vectors[:count]))
        mention_vectors.append(torch.stack(vectors[count:]))
        active_clause[i, :count] = True
        active_mention[i, :len(item['mentions'])] = True
        for m, (start, end, name) in enumerate(item['mentions']):
            home, = (k for k, (left, right) in enumerate(item['clauses']) if left <= start < end <= right)
            links[i, home, m] = True
            for k in range(count):
                delta = max(-4, min(4, home-k))
                relation[i,k,m] = torch.tensor((float(home == k), delta/4.))
            if item['gold'] and item['gold'][:2] == (home, name):
                joint[i, home, m] = True
        if item['gold']:
            evidence[i, item['gold'][0]] = True
    return dict(clauses=pad_sequence(clause_vectors, batch_first=True),
                mentions=pad_sequence(mention_vectors, batch_first=True), relation=relation,
                active_clause=active_clause, active_pair=active_clause[:, :, None] & active_mention[:, None, :],
                evidence=evidence, links=links, joint=joint)


def loss(scores, labels, mask, positive_weight):
    return F.binary_cross_entropy_with_logits(scores[mask], labels[mask].float(),
                                              pos_weight=scores.new_tensor(positive_weight))


def fit(batch, indices, seed, path):
    random = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    width = batch['clauses'].shape[-1]
    model = CandidateActionBinding(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.04)
    indices = torch.tensor(indices)
    for _ in range(180):
        take = indices[torch.randint(len(indices),(20,),generator=random)]
        mini = {name: values[take] for name, values in batch.items()}
        evidence, links, joint = model(mini['clauses'], mini['mentions'], mini['relation'])
        objective = (loss(evidence, mini['evidence'], mini['active_clause'], 2.5)
                     + .5 * loss(links, mini['links'], mini['active_pair'], 1.)
                     + loss(joint, mini['joint'], mini['active_pair'], 4.))
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    atomic_save(model.state_dict(), path)
    restored = CandidateActionBinding(width)
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    with torch.inference_mode():
        inputs = [batch[key] for key in ('clauses', 'mentions', 'relation')]
        scores = restored(*inputs)
        if not all(torch.equal(left,right) for left,right in zip(scores, model(*inputs), strict=True)):
            raise ValueError('A reloaded model changed its decision scores')
    return scores


def ranked(rows, scores, mask):
    choices = []
    for i, item in enumerate(rows):
        proposals = {}
        for clause, interval in enumerate(item['clauses']):
            for mention, (_, _, name) in enumerate(item['mentions']):
                if not mask[i, clause, mention]:
                    continue
                score = float(scores[i, clause, mention])
                if name not in proposals or score > proposals[name][0]:
                    proposals[name] = score, name, *interval
        choices.append(sorted(proposals.values(), key=lambda proposal: -proposal[0]))
    return choices


def decode(proposals, cutoff):
    # If scores tie exactly between distinct names, retain uncertainty.
    return [[options[0][1:]] if options and options[0][0] > cutoff
             and (len(options) == 1 or options[0][0] > options[1][0]) else [] for options in proposals]


def measure(rows, guesses):
    counts = Counter(turns=0, positive=0, negative=0, correct=0, false_writes=0,
                     wrong_entity=0, wrong_evidence=0, complete=0)
    details = []
    for item, options in zip(rows, guesses, strict=True):
        flags = []
        gold = item['gold']
        for name, start, end in options:
            if gold:
                _, target, left, right = gold
                overlap = max(0, min(right, end)-max(left, start))
                evidence_ok = overlap * 2 >= max(right,end)-min(left,start)
                flags.append(name == target and evidence_ok)
                counts['wrong_entity'] += int(name != target)
                counts['wrong_evidence'] += int(name == target and not evidence_ok)
            else:
                flags.append(False)
        matched = any(flags)
        false_writes = len(options)-int(matched)
        complete = false_writes == 0 and matched == bool(gold)
        counts.update(turns=1, positive=int(bool(gold)), negative=int(not gold), correct=int(matched),
                      false_writes=false_writes, complete=int(complete))
        details.append(dict(label=item['label'], text=item['text'], expected=gold,
                            proposed=options, matched=matched, false_writes=false_writes))
    return dict(counts=counts, details=details)


def evaluate(rows, guesses):
    views = {}
    for split in ('val', 'test', 'replay', 'contrast'):
        selected = [(item, options) for item, options in zip(rows, guesses, strict=True) if item['split'] == split]
        views[split] = measure(*zip(*selected, strict=True))
    return views


def calibrate(rows, proposals):
    subset = [(row, options) for row, options in zip(rows, proposals, strict=True) if row['split'] == 'val']
    data, options = zip(*subset, strict=True)
    observed = sorted({row[0][0] for row in options if row})
    cutoffs = [observed[0]-1, *((left+right)/2 for left,right in zip(observed,observed[1:])), observed[-1]+1]
    checks = [(measure(data,decode(options,cutoff))['counts'], cutoff) for cutoff in cutoffs]
    counts, cutoff = max(checks, key=lambda check: (-check[0]['false_writes'], check[0]['correct'], check[1]))
    return dict(cutoff=cutoff, calibration=counts, views=evaluate(rows, decode(proposals,cutoff)))


@torch.inference_mode()
def old_predictions(rows, features, present, offsets, files, width, thresholds):
    predictions = []
    for path in files:
        head = ActionSegmentScorer(features.shape[-1],width)
        head.load_state_dict(torch.load(path, map_location='cpu',weights_only=True))
        predictions.append(head(features, present))
    scores = torch.stack([logits for logits, _ in predictions]).mean(0)
    valid = predictions[0][1]
    choices = readings(scores,offsets,threshold=thresholds['cutoff'],nonoverlap=True)
    margins = (scores[...,1:]-scores[...,:1]).amax(-1).masked_fill(~valid,-torch.inf)
    gates = (margins.flatten(1).amax(-1) > thresholds['turn_cutoff']).tolist()
    proposals = []
    for item, spans, gate in zip(rows,choices,gates,strict=True):
        options = []
        if gate:
            for span in spans:
                names = {name for left,right,name in item['mentions'] if span.start <= left < right <= span.end}
                if span.action == 'choose' and len(names) == 1:
                    options.append((names.pop(), span.start, span.end))
        proposals.append(options)
    return evaluate(rows, proposals)


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    start = perf_counter()
    torch.set_num_threads(2)
    rows, archives = collect(args.crosswoz)
    configs = [args.baseline / 'result.json', args.training / 'result.json']
    baseline, trained = [json.loads(path.read_text(encoding='utf-8')) for path in configs]
    old = [args.training / f'natural_background-{seed}.pt' for seed in SEEDS]
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(root / name for root in args.layers for name in ('attention.pt', 'comparison.json')))
    sources = (*archives.values(), *configs, *old, *weights, Path(__file__),
               Path(__file__).parents[1] / 'spora/research_action_candidate_binding.py')
    digests = {path: sha(path) for path in sources}
    known = {Path(path).resolve(): digest for path,digest in trained['sources'].items()}
    if (any(known.get(path.resolve()) != digests[path] for path in weights)
            or any(trained['heads'].get(path.name) != digests[path] for path in old)):
        raise ValueError('A control weight does not match the prior audit')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism,runtime.state)
    if identity != trained['individual_sha256']:
        raise ValueError('The checkpoint refers to a different individual')
    layers = load_recurrent_replacements(decoder,args.layers,digests[args.checkpoint])
    if tuple(layers) != (19,22):
        raise ValueError('Expected the existing two recurrent layers')
    with using(layers,'recurrent'):
        features, present, offsets = capture(model,tokenizer,rows)
    batch = pack(rows,features,offsets)
    indices = [i for i,item in enumerate(rows) if item['split']=='train']
    args.output.mkdir(parents=True)
    controls = old_predictions(rows,features,present,offsets,old,baseline['max_span'],
                               trained['arms']['natural_background'])
    heads = [args.output / f'binding-{seed}.pt' for seed in SEEDS]
    runs = [fit(batch,indices,seed,path) for seed,path in zip(SEEDS,heads,strict=True)]
    evidence, _, joint = [torch.stack(items).mean(0) for items in zip(*runs,strict=True)]
    measured = {
        'old': {'views': controls},
        'adjacent': calibrate(rows,ranked(rows,evidence[:, :, None].expand_as(joint),batch['links'])),
        'learned': calibrate(rows,ranked(rows,joint,batch['active_pair'])),
    }
    if identity != frozen_digest(runtime.organism,runtime.state) or any(
        sha(path) != digest for path,digest in digests.items()
    ):
        raise ValueError('A source or individual changed')
    store_json(args.output/'result.json',
               dict(arms=measured, rows=Counter(item['split'] for item in rows),
                    heads={path.name: sha(path) for path in heads}, seconds=perf_counter()-start,
                    sources={str(path): digest for path,digest in digests.items()},
                    individual_sha256=identity))
    for tag, arm in measured.items():
        print(tag, {split: data['counts'] for split,data in arm['views'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'crosswoz', 'baseline', 'training', 'output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
