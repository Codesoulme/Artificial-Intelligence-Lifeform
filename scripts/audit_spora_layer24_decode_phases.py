"""Locate which layer-24 query steps change the freely generated revision."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_field_evidence_distance import (
    BALANCED_ORDERS, BUDGET, FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions,
    frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    prepare, reply, store_json, torch, using,
)
from scripts.audit_spora_layer24_revision_trace import exact_layer24_rows, grade, trial_cases
from spora.research_recurrent_decode import DynamicCache


ARMS = ('layer22','layers22_24','exact_answer','question_body','prompt_end','opening_four',
        'after_opening','prompt_and_opening','rating_prefix','archived_fork')
EARLY = 4
RATING = re.compile(r'评分\s*(?:(?:是|为|[:：])\s*)?(?:[0-5](?:\.[0-9]?)?)?$')


def value_swap(trial, tokenizer):
    revised=deepcopy(trial['case'])
    old,new=revised['old_values'][0],revised['values'][0]
    old_turn=revised['evidence_indices'][0]
    transcript='\n'.join(s for pair in revised['prefix'] for s in pair)
    if transcript.count(old)!=1 or new in transcript:
        raise ValueError('Swap needs a unique old rating and a disjoint new rating')
    pair, side=divmod(old_turn,2)
    before=revised['prefix'][pair][side]
    if before.count(old)!=1:
        raise ValueError('Canonical old rating is absent from its evidence turn')
    revised['prefix'][pair][side]=before.replace(old,new)
    revised['old_values'][0],revised['values'][0]=new,old
    order, history, question, ids=prepare(tokenizer,[revised],{
        trial['order']:BALANCED_ORDERS[trial['order']]
    })[0][0]
    if len(ids)!=len(trial['ids']) or ids==trial['ids'] or question!=trial['question']:
        raise ValueError('Value swap changed prompt shape or the final question')
    return {**trial,'case':revised,'order':order,'history':history,'question':question,'ids':ids,
            'variant':'swapped'}


def first_divergence(left,right):
    return next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),None)


def interval(arm, positions, n, question, fork, rating_active):
    if arm=='exact_answer':
        return positions>=question
    if arm=='question_body':
        return (positions>=question)&(positions<n-1)
    if arm=='prompt_end':
        return positions==n-1
    if arm=='opening_four':
        return (positions>=n)&(positions<n+EARLY)
    if arm=='after_opening':
        return positions>=n+EARLY
    if arm=='prompt_and_opening':
        return (positions>=n-1)&(positions<n+EARLY)
    if arm=='rating_prefix':
        return (positions>=n)&rating_active
    if arm=='archived_fork':
        return positions==n+fork-1 if fork is not None else torch.zeros_like(positions,dtype=torch.bool)
    raise ValueError('Unknown phase')


@contextmanager
def restore_phase(decoder, tokenizer, layer, trial, arm):
    if arm in ('layer22','layers22_24'):
        yield []
        return
    n=len(trial['ids'])
    visited=[]
    seen=[]
    live_rating=False

    def capture(_model,args,kwargs):
        nonlocal live_rating
        tokens=kwargs.get('input_ids')
        if tokens is None or tokens.shape[0]!=1:
            raise ValueError('Adaptive rating check needs one tokenized stream')
        ids=tokens[0].tolist()
        if not seen and ids[:n]!=trial['ids']:
            raise ValueError('Adaptive check did not receive the established prompt')
        positions = kwargs.get('cache_position')
        if positions is not None and positions.tolist() != list(range(len(seen), len(seen) + len(ids))):
            raise ValueError('Adaptive check requires an append-only stream')
        seen.extend(ids)
        tail=tokenizer.decode(seen[max(n,len(seen)-12):],skip_special_tokens=True).strip()
        live_rating=bool(RATING.search(tail))

    def select(positions):
        return interval(arm,positions,n,trial['boundary'],trial['fork'],live_rating)

    handle=decoder.base.register_forward_pre_hook(capture,with_kwargs=True) if arm=='rating_prefix' else None
    try:
        with exact_layer24_rows(layer,select,visited=visited):
            yield visited
    finally:
        if handle is not None:
            handle.remove()


def divergence_probe(decoder, tokenizer, trial, reference_rows, layer, arm):
    """Compare the first different next token on the shared recorded prefix."""
    fork=trial['fork']
    if fork is None or trial['variant']!='original' or arm=='rating_prefix':
        return None
    original, exactly=reference_rows['layers22_24'],reference_rows['layer22']
    previous=exactly[:fork]
    device=decoder.base.device
    cache=DynamicCache(config=decoder.base.config)
    with restore_phase(decoder,tokenizer,layer,trial,arm):
        for input_ids in (trial['ids'], *([token] for token in previous)):
            tokens=torch.tensor([input_ids],device=device)
            scores=decoder(input_ids=tokens,use_cache=True,past_key_values=cache,
                           logits_to_keep=1).logits[0,-1].float()
    a,b=exactly[fork],original[fork]
    return {'position':len(trial['ids'])+fork-1,'prefix':tokenizer.decode(previous,skip_special_tokens=True),
            'exact_choice':tokenizer.decode([a]),'recurrent_choice':tokenizer.decode([b]),
            'exact_rank':int((scores>scores[a]).sum())+1,'recurrent_rank':int((scores>scores[b]).sum())+1,
            'exact_minus_recurrent':float(scores[a]-scores[b])}


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    torch.set_num_threads(2)
    files=(Path(__file__),Path('scripts/audit_spora_layer24_revision_trace.py'),
           Path('scripts/audit_spora_field_evidence_distance.py'),args.checkpoint,
           args.previous/'result.json',*(MODEL/name for name in FILES),
           *(folder/name for folder in (args.layer22,args.layer24) for name in ('attention.pt','comparison.json')),
           *(args.reference/name for name in ('cases.json','layers22_24.json','contextual-rating-rescore.json')))
    sources={p:digest(p) for p in files}
    previous=json.loads((args.previous/'result.json').read_text(encoding='utf-8'))
    pinned={Path(p).resolve():sha for p,sha in previous['sources'].items()}
    if any(pinned.get(p.resolve())!=sources[p] for p in (
        args.checkpoint,args.layer22/'attention.pt',args.layer24/'attention.pt',
        args.reference/'cases.json',*(MODEL/name for name in FILES)
    )):
        raise ValueError('The archived failures used different inputs')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    trials=trial_cases(args.reference,tokenizer)
    archived={}
    for trial,left,right in zip(trials,previous['arms']['layers22_24']['rows'],previous['arms']['layer22']['rows'],strict=True):
        key=trial['case']['dialogue'],trial['order']
        if key!=(left['dialogue'],left['order']) or key!=(right['dialogue'],right['order']):
            raise ValueError('Archived and current prompts disagree')
        old,exact=left['answer']['token_ids'],right['answer']['token_ids']
        fork=first_divergence(old,exact)
        if trial['failure_case'] and fork is None:
            raise ValueError('Expected a different factual answer in the reference')
        archived[key]={'layers22_24':old,'layer22':exact}
        trial.update(fork=fork,variant='original')
    trials.extend(value_swap(trial,tokenizer) for trial in tuple(trials) if trial['failure_case'])
    print('replayed cases',len(trials),'archived forks',[t['fork'] for t in trials],flush=True)
    base=load_full_streamed(stage_output_projection=True)
    rotary=base.model.rotary_emb
    runtime=load_integrated_runtime(args.checkpoint,base,MODEL,disposable_base=True)
    decoder=runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position<POSITIONS:
        extend_positions(decoder,rotary,POSITIONS)
    replacements=load_recurrent_replacements(decoder,(args.layer22,args.layer24),sources[args.checkpoint])
    if tuple(replacements)!=(22,24):
        raise ValueError('Expected the two audited replacement layers')
    identity=frozen_digest(runtime.organism,runtime.state)
    if identity!=previous['individual_sha256']:
        raise ValueError('Archived case used another individual')
    layer=replacements[24][1]
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()

    arms={}
    for arm in ARMS:
        arm_start=perf_counter()
        layers={22:replacements[22]} if arm=='layer22' else replacements
        summaries={}
        rows=[]
        with using(layers,'recurrent'):
            for trial in trials:
                key=trial['case']['dialogue'],trial['order']
                with restore_phase(decoder,tokenizer,layer,trial,arm) as visited:
                    answer=reply(decoder,tokenizer,trial['history'],trial['question'],device='cuda',
                                 deepseek=True,limit=BUDGET,eos=[tokenizer.eos_token_id],expected_prompt=trial['ids'])
                if trial['variant']=='original' and arm in archived[key] and answer['token_ids']!=archived[key][arm]:
                    raise ValueError(f'Archived baseline did not reproduce: {arm} {key}')
                grade_row=grade(answer,trial['case'])
                group=('swapped' if trial['variant']=='swapped' else 'previous_failure'
                       if trial['failure_case'] else 'near_control')
                stats=summaries.setdefault(group,Counter())
                stats.update(total=1,passed=grade_row['passed'],new_value=grade_row['required'][0],
                             retained_value=grade_row['required'][1],exact_queries=len(visited))
                fork=divergence_probe(decoder,tokenizer,trial,archived[key],layer,arm)
                rows.append({'dialogue':key[0],'order':key[1],'group':group,'variant':trial['variant'],
                             'expected':trial['case']['values'],'old':trial['case']['old_values'],
                             'restore_positions':visited,'grade':grade_row,'answer':answer,'divergence':fork})
        arms[arm]={'rows':rows,'summary':summaries,'seconds':perf_counter()-arm_start}
        store_json(args.output/f'{arm}.json',arms[arm])
        print(arm,{group:dict(stats) for group,stats in summaries.items()},flush=True)
    if identity!=frozen_digest(runtime.organism,runtime.state) or any(digest(path)!=sha for path,sha in sources.items()):
        raise ValueError('Original weights or individual changed')
    store_json(args.output/'result.json',{'arms':arms,'early_positions':EARLY,
               'sources':{str(p):sha for p,sha in sources.items()},'individual_sha256':identity,
               'seconds':perf_counter()-start,'peak_cuda_bytes':torch.cuda.max_memory_allocated()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','layer22','layer24','reference','previous','output'):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
