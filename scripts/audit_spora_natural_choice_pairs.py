"""Replay selection heads on original, same-name CrossWOZ test pairs."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from scripts.audit_spora_action_segment_scorer import (
    FILES, MODEL, SEEDS, AutoTokenizer, capture, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, readings, sha, torch, using,
)
from scripts.audit_spora_multi_action_spans import intersection
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.research_action_segment_scorer import ActionSegmentScorer
from spora.research_action_spans import ActionSpan


TEST_HASH = 'e57703894995211bba8638f130dc7df81e8992b71f3c05c10022ad23d6ca5310'

# Each choice span was reviewed against the source text. The paired turn asks
# about the same recommended entity without committing to it.
PAIRS = (
    ('4635', 2, '就选7天连锁酒店(北京天坛东门地铁站店)吧', '6867', 4),
    ('5673', 6, '就去故宫吧', '8970', 2),
    ('10776', 2, '就去北京欢乐谷吧', '5331', 2),
    ('11729', 18, '我就去如家商旅酒店(北京牡丹园地铁站店)就行', '10916', 14),
    ('290', 2, '那就选择雅悦酒店(北京西直门店)吧', '7242', 2),
    ('6549', 10, '那就去北京野生动物园吧', '4327', 10),
    ('10413', 2, '那我就去北京丰荣君华酒店好了', '6613', 2),
    ('8759', 6, '就去爆肚金生隆好了', '10582', 2),
    ('10560', 2, '就去798艺术区吧', '12247', 2),
    ('8797', 6, '那就去京味斋烤鸭店(劲松店)吃好了', '9945', 10),
    ('12187', 6, '就去全聚德烤鸭店(清华园店)吧', '11981', 2),
    ('11475', 2, '那我选择北京都季商旅酒店吧', '459', 8),
    ('9581', 2, '就去天坛好了', '10', 10),
    ('11035', 16, '就去景山公园了', '5338', 32),
    ('12061', 2, '就去中安之家连锁(北京中安宾馆)吧', '343', 2),
    ('9756', 8, '那就选朝阳剧场杂技吧', '5923', 24),
)


def reviewed_rows(archive):
    if sha(archive) != TEST_HASH:
        raise ValueError('Unexpected CrossWOZ test archive')
    with ZipFile(archive) as bundle:
        documents = json.loads(bundle.read('test.json'))
    used_dialogues = set()
    rows = []
    for choice_doc, choice_turn, phrase, inquiry_doc, inquiry_turn in PAIRS:
        pair = []
        for source, turn in ((choice_doc, choice_turn), (inquiry_doc, inquiry_turn)):
            messages = documents[source]['messages']
            current, previous = messages[turn], messages[turn-1]
            text = current['content']
            actions = current['dialog_act']
            names = {
                value for act, _, slot, value in actions
                if act == 'Inform' and slot == '名称'
                and value in text and value in previous['content']
            }
            if (source in used_dialogues or current['role'] != 'usr'
                    or previous['role'] != 'sys' or len(names) != 1
                    or not any(act[0] == 'Request' for act in actions)):
                raise ValueError(f'Unexpected source turn {source}/{turn}')
            used_dialogues.add(source)
            pair.append(dict(dialogue=source, turn=turn, text=text, name=names.pop()))
        choice, inquiry = pair
        if choice['name'] != inquiry['name'] or choice['name'] not in phrase:
            raise ValueError('Paired recommendation changed')
        if choice['text'].count(phrase) != 1:
            raise ValueError(f'Choice evidence moved in {choice_doc}/{choice_turn}')
        start = choice['text'].index(phrase)
        choice['gold'] = ActionSpan('choose', start, start+len(phrase))
        inquiry['gold'] = None
        rows.extend(pair)
    if len({row['text'] for row in rows}) != len(rows):
        raise ValueError('Repeated test utterance')
    return rows


def score(rows, decoded):
    counts = Counter(dict(true_writes=0, missed_writes=0, false_writes=0,
                          false_choice_turns=0, fully_correct_pairs=0))
    pair_flags, details = [], []
    for row, spans in zip(rows, decoded, strict=True):
        gold = row['gold']
        proposed = [span for span in spans if span.action == 'choose']
        bound = [span for span in proposed if row['name'] in row['text'][span.start:span.end]]
        matched = gold is not None and any(intersection(span, gold) >= .5 for span in bound)
        false_writes = len(bound) - int(matched)
        counts.update(true_writes=int(matched), missed_writes=int(gold is not None and not matched),
                      false_writes=false_writes, false_choice_turns=int(gold is None and bool(proposed)))
        pair_flags.append((matched and len(bound) == 1) if gold is not None else not proposed)
        if len(pair_flags) == 2:
            counts['fully_correct_pairs'] += int(all(pair_flags))
            pair_flags.clear()
        details.append(dict(dialogue=row['dialogue'], turn=row['turn'], text=row['text'],
                            name=row['name'], gold=asdict(gold) if gold else None,
                            proposals=[asdict(span) for span in proposed], matched=matched,
                            false_writes=false_writes))
    return dict(counts=counts, details=details)


def replay(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    torch.set_num_threads(2)
    rows = reviewed_rows(args.archive)
    baseline_file = args.baseline / 'result.json'
    record_file = args.training / 'result.json'
    baseline = json.loads(baseline_file.read_text(encoding='utf-8'))
    trained = json.loads(record_file.read_text(encoding='utf-8'))
    sets = {'previous': [args.baseline / f'segments-{seed}.pt' for seed in SEEDS]}
    sets.update({tag: [args.training / f'{tag}-{seed}.pt' for seed in SEEDS]
                 for tag in ('natural_background', 'boundary_ranking')})
    backbone = (args.checkpoint, *(MODEL / name for name in FILES),
                *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    head_files = [path for files in sets.values() for path in files]
    sources = (*backbone, *head_files, args.archive, baseline_file, record_file, Path(__file__))
    digests = {path: sha(path) for path in sources}
    known = {Path(path).resolve(): digest for path,digest in trained['sources'].items()}
    if any(known.get(path.resolve()) != digests[path] for path in backbone):
        raise ValueError('Replay requires the action-boundary training backbone')
    for tag, files in sets.items():
        head_digests = (baseline if tag == 'previous' else trained)['heads']
        if any(digests[path] != head_digests[path.name] for path in files):
            raise ValueError('A trained head does not match its recorded digest')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != trained['individual_sha256']:
        raise ValueError('Replay requires the original individual state')
    layers = load_recurrent_replacements(decoder, args.layers, digests[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected two recurrent layers')
    with using(layers, 'recurrent'):
        features, present, offsets = capture(model, tokenizer, rows)
    arms = {}
    for tag, paths in sets.items():
        prediction = []
        for path in paths:
            head = ActionSegmentScorer(features.shape[-1], baseline['max_span'])
            head.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            with torch.inference_mode():
                prediction.append(head(features, present))
        scores = torch.stack([logits for logits, _ in prediction]).mean(0)
        valid = prediction[0][1]
        thresholds = trained['arms'][tag]
        selected = readings(scores, offsets, threshold=thresholds['cutoff'], nonoverlap=True)
        margins = (scores[..., 1:] - scores[..., :1]).amax(-1).masked_fill(~valid, -torch.inf)
        passes = margins.flatten(1).amax(-1) > thresholds['turn_cutoff']
        gated = [spans if passed else [] for spans, passed in zip(selected, passes.tolist(), strict=True)]
        arms[tag] = dict(raw=score(rows, selected), gated=score(rows, gated))
        print(tag, {mode: result['counts'] for mode, result in arms[tag].items()}, flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
        sha(path) != digest for path, digest in digests.items()
    ):
        raise ValueError('A replay input changed during evaluation')
    args.output.mkdir(parents=True)
    store_json(args.output / 'result.json',
               dict(pairs=len(PAIRS), arms=arms, seconds=perf_counter()-started,
                    sources={str(path): digest for path, digest in digests.items()},
                    individual_sha256=identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'archive', 'baseline', 'training', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    replay(parser.parse_args())
