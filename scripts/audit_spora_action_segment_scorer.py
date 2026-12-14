"""Evaluate full action spans with an explicit background and nonoverlap decoding."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts.audit_spora_confirmation_evidence import CALIBRATION, TRAIN
from scripts.audit_spora_multi_action_spans import capture, paired_rows, review_rows, score_decoded
from scripts.audit_spora_crosswoz_same_type_binding import examples
from scripts.audit_spora_ocnli_backbones import (
    FILES, MODEL, SEEDS, AutoTokenizer, frozen_digest, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, sha, torch, using,
)
from scripts.audit_spora_reference_and_abstention import action_examples
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_action_spans import ACTS, ActionSpan, encode_labels
from spora.research_action_segment_scorer import ActionSegmentScorer, select_action_segments


NULL_FORMS = {
    'train': '候选名单里的两处是{a}和{b}，资料都在这里。',
    'calibration': '这里有{a}与{b}两份说明，这一页列的是名称。',
    'held_null': '表上写的是{a}和{b}，每处都单独列了一行。',
}


def with_null(split, names):
    return [dict(split=split,group=f'{split}/empty/{i}',text=NULL_FORMS[split].format(a=a,b=b),
                 spans=[],targets=[],candidates=list(enumerate((a,b)))) for i,(a,b) in enumerate(names)]


def dataset(review, archive, durec, natural):
    with ZipFile(archive) as bundle:
        context = examples(review, json.loads(bundle.read(review['member'])))
    names = {'train': [(a,b) for _,_,a,b in TRAIN[:8]],
             'calibration': [(a,b) for _,_,a,b in CALIBRATION],
             'held': [tuple(item['title'] for item in row['candidates']) for row in context if row['tag']=='older'][:6]}
    vocab = [set(item for pair in names[split] for item in pair) for split in names]
    if sum(map(len,vocab)) != len(set.union(*vocab)):
        raise ValueError('Candidate names overlap across splits')
    rows = [row for split,pairs in names.items() for row in paired_rows(split,pairs)]
    rows += with_null('train',names['train']) + with_null('calibration',names['calibration'])
    rows += with_null('held_null',names['held'])
    with ZipFile(durec) as bundle:
        for item in action_examples(bundle):
            if item['split']=='train':
                text = item['user']
                rows.append(dict(split='natural_train',group=f'durec/{item["line"]}',text=text,
                                 spans=[ActionSpan(item['act'],0,len(text))],targets=[],candidates=[]))
    return rows + natural


def build_supervision(rows, offsets):
    supervision = []
    for row, mapping in zip(rows,offsets,strict=True):
        if row['split'] not in ('train','natural_train'):
            supervision.append(None)
            continue
        _, spans = encode_labels(mapping, row['spans'])
        supervision.append([(positions[0], positions[-1]-positions[0]+1, ACTS.index(span.action)+1)
                            for span, positions in zip(row['spans'],spans,strict=True)])
    return supervision


def boundary_pairs(gold, count, width):
    occupied = {(left,size) for left,size,_ in gold}
    pairs = []
    for left,size,label in gold:
        end = left + size
        for dl in range(-2,3):
            for dr in range(-2,3):
                start, stop = left+dl, end+dr
                alt = stop-start
                if (not 0 < abs(dl)+abs(dr) <= 2 or not (0 <= start < stop <= count and alt <= width)
                        or (start,alt) in occupied):
                    continue
                overlap = min(end,stop)-max(left,start)
                if overlap * 2 >= max(end,stop)-min(left,start):
                    pairs.append((left,size-1,label,start,alt-1))
    return pairs


def ranking_penalties(scores, pairs):
    row = torch.arange(len(scores),device=scores.device)[:,None]
    left, size, label, other, alternate = pairs.unbind(-1)
    correct = scores[row,left,size,label]-scores[row,left,size,0]
    negative = scores[row,other,alternate,label]-scores[row,other,alternate,0]
    return F.softplus(.7 + negative - correct), correct > negative


def train(features, present, supervision, width, seed, path, *, boundary_weight=0.):
    indices = [i for i,gold in enumerate(supervision) if gold is not None]
    x, mask = features[indices], present[indices]
    starts = torch.arange(x.shape[1])
    stop = starts[:,None]+torch.arange(1,width+1)[None,:]
    valid = stop[None,:,:] <= mask.sum(-1)[:,None,None]
    target = torch.full(valid.shape,-100,dtype=torch.long).masked_fill(valid,0)
    for j,i in enumerate(indices):
        for left,size,label in supervision[i]:
            if size > width or target[j,left,size-1] != 0:
                raise ValueError('A training span is not representable')
            target[j,left,size-1] = label
    frequencies = target[target>=0].bincount(minlength=len(ACTS)+1)
    weights = frequencies.float().clamp_min(1).rsqrt()
    pair_tensor, pair_mask = None, None
    if boundary_weight:
        pairs = [torch.tensor(boundary_pairs(supervision[i], int(present[i].sum()), width),dtype=torch.long).reshape(-1,5)
                 for i in indices]
        pair_tensor = pad_sequence(pairs,batch_first=True)
        pair_mask = torch.arange(pair_tensor.shape[1])[None,:] < torch.tensor([len(items) for items in pairs])[:,None]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    scorer = ActionSegmentScorer(x.shape[-1],width)
    opt = torch.optim.AdamW(scorer.parameters(),lr=.004,weight_decay=.04)
    for _ in range(260):
        batch = torch.randint(len(x),(12,),generator=generator)
        opt.zero_grad(set_to_none=True)
        scores,_ = scorer(x[batch],mask[batch])
        loss = F.cross_entropy(scores.flatten(0,2),target[batch].flatten(),weight=weights,ignore_index=-100)
        if pair_tensor is not None:
            penalties,_ = ranking_penalties(scores,pair_tensor[batch])
            valid_pairs = pair_mask[batch]
            loss = loss + boundary_weight * (penalties * valid_pairs).sum() / valid_pairs.sum().clamp_min(1)
        loss.backward()
        opt.step()
    atomic_save(scorer.state_dict(),path)
    restored = ActionSegmentScorer(x.shape[-1],width)
    restored.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    with torch.inference_mode():
        scores, observed = restored(features,present)
        check,_ = scorer(features,present)
        if not torch.equal(scores,check) or not torch.equal(observed[indices],valid):
            raise ValueError('Span scorer or lattice mask changed')
        return scores


def readings(logits, offsets, *, threshold, nonoverlap):
    return [select_action_segments(values,positions,threshold=threshold,nonoverlap=nonoverlap)
            for values,positions in zip(logits,offsets,strict=True)]


def calibrate(rows, logits, offsets):
    indices = [i for i,row in enumerate(rows) if row['split']=='calibration']
    data, positions = [rows[i] for i in indices], [offsets[i] for i in indices]
    scores = logits[indices]
    margins = (scores[..., 1:] - scores[..., :1]).max(dim=-1).values
    observed = torch.cat([margins[i,left,:len(mapping)-left]
                          for i,mapping in enumerate(positions) for left in range(len(mapping))])
    # Quantiles add candidates from the actual calibration score range, including negative margins.
    cutoffs = set(torch.quantile(observed,torch.linspace(0,1,41)).tolist())
    cutoffs.update((-2.,-1.,0.,.5,1.,2.,3.,4.,6.,8.,16.))
    attempts = []
    for cutoff in sorted(cutoffs):
        decoded = readings(scores,positions,threshold=cutoff,nonoverlap=True)
        report = score_decoded(data,decoded,splits=('calibration',))['summary']['calibration']
        f1 = 2*report['recovered']/max(1,report['expected']+report['emitted'])
        null_outputs = sum(len(pred) for row,pred in zip(data,decoded,strict=True) if not row['spans'])
        attempts.append(dict(threshold=cutoff,span_f1=f1,empty_turn_outputs=null_outputs,summary=report))
    best = max(attempts,key=lambda trial:(trial['span_f1'],-trial['empty_turn_outputs'],trial['threshold']))
    return best['threshold'],attempts


def calibrated_turn_gate(rows, logits, offsets, spans):
    """Calibrate a separate empty-turn gate without changing within-turn span ranks."""
    margins = (logits[..., 1:] - logits[..., :1]).max(dim=-1).values
    best = [max((float(margins[i,left,:len(mapping)-left].max()) for left in range(len(mapping))), default=-float('inf'))
            for i,mapping in enumerate(offsets)]
    cutoff = max(gain for row,gain in zip(rows,best,strict=True)
                 if row['split']=='calibration' and not row['spans'])
    return [selected if gain > cutoff else [] for selected,gain in zip(spans,best,strict=True)], cutoff


def main(args):
    started = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    archive = Path(review['source'])
    prior = json.loads(args.previous.read_text(encoding='utf-8'))
    files = (args.checkpoint,*(MODEL / name for name in FILES),
             *(folder / name for folder in args.layers for name in ('attention.pt','comparison.json')))
    natural, sources, omitted = review_rows(args.spans)
    inputs = (*files,args.review,archive,args.durec,args.spans,args.previous,Path(__file__),
              Path(__file__).parents[1] / 'spora/research_action_segment_scorer.py',
              Path(__file__).with_name('audit_spora_multi_action_spans.py'))
    replay_record = args.replay_heads / 'result.json' if args.replay_heads else None
    replay_files = [args.replay_heads / f'segments-{seed}.pt' for seed in SEEDS] if args.replay_heads else []
    if replay_record:
        inputs = (*inputs,replay_record,*replay_files)
    digests = {**sources,**{path:sha(path) for path in inputs}}
    previous = {Path(path).resolve(): digest for path,digest in prior['sources'].items()}
    if digests[archive] != review['source_sha256'] or any(previous.get(path.resolve()) != digests[path] for path in (*files,args.durec)):
        raise ValueError('Input sources must match the previous experiment')
    rows = dataset(review,archive,args.durec,natural)
    replay = None
    if replay_record:
        replay = json.loads(replay_record.read_text(encoding='utf-8'))
        if any(digests[path] != replay['heads'][path.name] for path in replay_files):
            raise ValueError('Replay heads differ from their recorded digests')
        rows = [row for row in rows if row['split'] not in ('train','natural_train')]
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism,runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('Original individual changed')
    layers = load_recurrent_replacements(decoder,args.layers,digests[args.checkpoint])
    if tuple(layers) != (19,22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers,'recurrent'):
        features,present,offsets = capture(model,tokenizer,rows)
    args.output.mkdir(parents=True)
    saved = {}
    scores = []
    if replay:
        if replay['individual_sha256'] != identity:
            raise ValueError('Replay heads used a different individual')
        width = replay['max_span']
        with torch.inference_mode():
            for path in replay_files:
                scorer = ActionSegmentScorer(features.shape[-1],width)
                scorer.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
                scores.append(scorer(features,present)[0])
                saved[path.name] = digests[path]
    else:
        supervision = build_supervision(rows,offsets)
        width = max(24,max(size for gold in supervision if gold for _,size,_ in gold))
        for seed in SEEDS:
            target = args.output / f'segments-{seed}.pt'
            scores.append(train(features,present,supervision,width,seed,target))
            saved[target.name] = sha(target)
    scores = torch.stack(scores).mean(0)
    cutoff, calibration = calibrate(rows,scores,offsets)
    results = {}
    for name,threshold,overlap in (('all_positive',0.,False),('nonoverlap',0.,True),('old_cutoff',-2.,True),
                                   ('calibrated',cutoff,True)):
        decoded = readings(scores,offsets,threshold=threshold,nonoverlap=overlap)
        results[name] = score_decoded(rows,decoded,splits=('held','held_null','natural'))
        print(name,results[name]['summary'],flush=True)
    gated, turn_cutoff = calibrated_turn_gate(rows,scores,offsets,decoded)
    results['calibrated_turn_gate'] = score_decoded(rows,gated,splits=('held','held_null','natural'))
    if identity != frozen_digest(runtime.organism,runtime.state) or any(sha(path) != digest for path,digest in digests.items()):
        raise ValueError('A source or original individual changed')
    score_file = args.output / 'span-scores.pt'
    atomic_save(dict(scores=scores,offsets=offsets),score_file)
    store_json(args.output / 'result.json',dict(arms=results,calibration=calibration,cutoff=cutoff,turn_cutoff=turn_cutoff,max_span=width,
               rows=Counter(row['split'] for row in rows),unsupported_natural_spans=omitted,heads=saved,
               score_sha256=sha(score_file),
               sources={str(path):value for path,value in digests.items()},individual_sha256=identity,
               seconds=perf_counter()-started,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','review','durec','spans','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    parser.add_argument('--replay-heads',type=Path)
    main(parser.parse_args())
