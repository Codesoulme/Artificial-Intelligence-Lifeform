"""Compare near-boundary training on the same data with real background utterances."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from scripts.audit_spora_action_segment_scorer import (
    FILES, MODEL, SEEDS, AutoTokenizer, boundary_pairs, build_supervision, calibrate, calibrated_turn_gate,
    capture, dataset, frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    ranking_penalties, readings, review_rows, score_decoded, sha, torch, train, using,
)
from scripts.audit_spora_clause_bound_actions import TRAIN_HASH
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_action_segment_scorer import ActionSegmentScorer
from spora.research_action_spans import ACTS, encode_labels


# Original CrossWOZ turn references, reviewed as having none of the four target actions in this turn.
BACKGROUND = {
    'train': (('8506',4),('60',8),('11147',28),('10564',20),('11579',6),('10421',22),
              ('11178',10),('9343',18),('2397',8),('10714',22),('8856',14),('10270',8)),
    'calibration': (('9707',14),('7804',28),('7633',16),('3697',20),('9499',12)),
    'natural_null': (('4620',20),('8515',20),('11889',20),('8680',14),('411',10),
                     ('12348',16),('9651',12),('10357',14)),
}


def original_background(train_path, validation_path):
    docs = {}
    for key,path in (('train',train_path),('val',validation_path)):
        with ZipFile(path) as bundle:
            docs[key] = json.loads(bundle.read(f'{key}.json'))
    rows, text_partitions = [], {}
    for split, items in BACKGROUND.items():
        member = 'train' if split == 'train' else 'val'
        for dialogue, turn in items:
            msg = docs[member][dialogue]['messages'][turn]
            if msg['role'] != 'usr' or not msg['dialog_act'] or any(act[0] != 'General' for act in msg['dialog_act']):
                raise ValueError('Background metadata no longer points to a reviewed general user turn')
            text = msg['content']
            key = re.sub(r'[^\w]', '', text)
            if key in text_partitions and text_partitions[key] != split:
                raise ValueError('Duplicate no-action text across partitions')
            text_partitions[key] = split
            rows.append(dict(split=split,group=f'crosswoz/{member}/{dialogue}/{turn}',text=text,
                             spans=[],targets=[],candidates=[]))
    return rows


def ranking_diagnostic(rows, offsets, logits, width):
    counts = Counter()
    for row, mapping, scores in zip(rows,offsets,logits,strict=True):
        if row['split'] != 'held':
            continue
        _, spans = encode_labels(mapping,row['spans'])
        gold = [(pos[0],pos[-1]-pos[0]+1,ACTS.index(span.action)+1)
                for pos,span in zip(spans,row['spans'],strict=True)]
        counts['missed_lattice'] += sum(size > width for _,size,_ in gold)
        pairs = boundary_pairs([item for item in gold if item[1] <= width],len(mapping),width)
        if pairs:
            _, correct = ranking_penalties(scores[None],torch.tensor(pairs)[None])
            verdicts = correct[0].tolist()
            grouped = {}
            for pair,ok in zip(pairs,verdicts,strict=True):
                grouped.setdefault(pair[:3],[]).append(ok)
            counts.update(pairs=len(pairs), ranked=sum(verdicts), tested_spans=len(grouped),
                          against_all=sum(all(values) for values in grouped.values()))
    return counts


def evaluate(rows, offsets, logits, width):
    threshold, checks = calibrate(rows,logits,offsets)
    decoded = readings(logits,offsets,threshold=threshold,nonoverlap=True)
    gated, turn = calibrated_turn_gate(rows,logits,offsets,decoded)
    views = ('held','held_null','natural','natural_null')
    return dict(cutoff=threshold,turn_cutoff=turn,calibration=checks,
                ranking=ranking_diagnostic(rows,offsets,logits,width),
                raw=score_decoded(rows,decoded,splits=views), gated=score_decoded(rows,gated,splits=views))


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    archive = Path(review['source'])
    record = args.previous / 'result.json'
    previous = json.loads(record.read_text(encoding='utf-8'))
    headfiles = [args.previous / f'segments-{seed}.pt' for seed in SEEDS]
    weights = (args.checkpoint,*(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt','comparison.json')))
    natural, sources, omitted = review_rows(args.spans)
    paths = (*weights,*headfiles,args.review,archive,args.durec,args.train,args.spans,record,Path(__file__),
             Path(__file__).with_name('audit_spora_action_segment_scorer.py'),
             Path(__file__).parents[1] / 'spora/research_action_segment_scorer.py')
    digests = {**sources,**{path:sha(path) for path in paths}}
    known = {Path(path).resolve(): checksum for path,checksum in previous['sources'].items()}
    if (digests[archive] != review['source_sha256'] or digests[args.train] != TRAIN_HASH
            or any(known.get(path.resolve()) != digests[path] for path in (*weights,args.durec))
            or any(digests[path] != previous['heads'][path.name] for path in headfiles)):
        raise ValueError('Data, model or reference head changed')
    rows = dataset(review,archive,args.durec,natural)+original_background(args.train,archive)
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint,base,MODEL,disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism,runtime.state)
    if identity != previous['individual_sha256']:
        raise ValueError('Individual does not match prior span experiment')
    layers = load_recurrent_replacements(decoder,args.layers,digests[args.checkpoint])
    if tuple(layers) != (19,22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers,'recurrent'):
        features,present,offsets = capture(base,tokenizer,rows)
    args.output.mkdir(parents=True)
    vector_file = args.output / 'features.pt'
    atomic_save(dict(features=features,present=present,offsets=offsets),vector_file)
    width = previous['max_span']
    supervision = build_supervision(rows,offsets)
    result, saved = {}, {}
    for tag, multiplier in (('previous',None),('natural_background',0.),('boundary_ranking',.35)):
        take = []
        for seed, prior in zip(SEEDS,headfiles,strict=True):
            if multiplier is None:
                head = ActionSegmentScorer(features.shape[-1],width)
                head.load_state_dict(torch.load(prior,weights_only=True,map_location='cpu'))
                with torch.inference_mode():
                    take.append(head(features,present)[0])
            else:
                path = args.output / f'{tag}-{seed}.pt'
                take.append(train(features,present,supervision,width,seed,path,boundary_weight=multiplier))
                saved[path.name] = sha(path)
        result[tag] = evaluate(rows,offsets,torch.stack(take).mean(0),width)
        print(tag,result[tag]['ranking'],result[tag]['raw']['summary'],result[tag]['gated']['summary'],flush=True)
    if identity != frozen_digest(runtime.organism,runtime.state) or any(sha(path) != val for path,val in digests.items()):
        raise ValueError('A source or original individual changed')
    store_json(args.output / 'result.json',dict(arms=result,rows=Counter(row['split'] for row in rows),
               backgrounds=BACKGROUND, heads=saved, feature_sha256=sha(vector_file),omitted_natural_spans=omitted,
               sources={str(path):val for path,val in digests.items()},individual_sha256=identity,
               seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','review','train','durec','spans','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
