"""Validate the opening attention window across fields and test bounded exact keys."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_field_evidence_distance import (
    BUDGET, FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions,
    frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    reply, store_json, torch, using,
)
from scripts.audit_spora_layer24_decode_phases import EARLY, value_swap
from scripts.audit_spora_layer24_recent import reference_cases, revision_metrics
from scripts.audit_spora_layer24_revision_trace import exact_layer24_rows, grade, trial_cases


RECENT = 128
PADDING = 2


def evidence_positions(tokenizer, trial):
    case=trial['case']
    label, other=case['fields']
    value, unchanged=case['values']
    entity=case['entity']
    text_a=f'更正手头资料，{entity}的{label}更新为{value}。'
    text_b=f'{entity}的{other}{"也更新为" if case["dual"] else "核对过，仍是"}{unchanged}。'
    rendered=tokenizer.apply_chat_template([*trial['history'],{'role':'user','content':trial['question']}],
                                           tokenize=False,add_generation_prompt=True)+'</think>\n\n'
    parsed=tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
    if parsed['input_ids']!=trial['ids']:
        raise ValueError('Evidence locations use a different prompt')
    retained=set()
    for text in (text_a,text_b):
        if rendered.count(text)!=1:
            raise ValueError('Expected one visible source span per field')
        start=rendered.index(text)
        end=start+len(text)
        selected=[i for i,(left,right) in enumerate(parsed['offset_mapping']) if left<end and right>start]
        if not selected:
            raise ValueError('Visible evidence could not be tokenized')
        retained.update(range(max(0,selected[0]-PADDING),min(len(trial['ids']),selected[-1]+PADDING+1)))
    return tuple(sorted(retained))


def restored_reply(decoder, tokenizer, layer, case, mode):
    n=len(case['ids'])
    visited=[]
    stats={}
    selected=() if mode!='evidence_and_recent' else evidence_positions(tokenizer,case)
    positions=torch.tensor(selected,dtype=torch.long,device=decoder.base.device)

    def choose(steps):
        return (steps>=n)&(steps<n+EARLY)

    def retain(steps):
        suffix=(steps>=max(0,n-RECENT))&(steps<n+EARLY)
        return suffix if not len(positions) else suffix | torch.isin(steps,positions)

    with exact_layer24_rows(layer,choose,visited=visited,retain=None if mode=='full' else retain,stats=stats):
        given=reply(decoder,tokenizer,case['history'],case['question'],device='cuda',
                    deepseek=True,limit=BUDGET,eos=[tokenizer.eos_token_id],expected_prompt=case['ids'])
    if visited!=list(range(n,n+min(EARLY,max(0,len(given['token_ids'])-1)))):
        raise ValueError('The experimental window did not capture the expected causal queries')
    if mode!='full' and stats['max_positions']>RECENT+len(selected)+EARLY:
        raise ValueError('The bounded exact branch kept too many entries')
    return {**given,'score':grade(given,case['case']),'memory':stats,
            'selected_evidence_positions':list(selected),'restored_queries':visited}


def improvements(old, candidate):
    counts=Counter()
    for before,after in zip(old,candidate,strict=True):
        for order,previous in before['outputs'].items():
            current=after['outputs'][order]
            left,right=previous['score']['passed'],current['score']['passed']
            second_before,second_after=previous['score']['required'][1],current['score']['required'][1]
            counts['recovered']+=right and not left
            counts['regressed']+=left and not right
            counts['second_recovered']+=second_after and not second_before
            counts['second_regressed']+=second_before and not second_after
            counts['same_tokens']+=previous['token_ids']==current['token_ids']
    return counts


def cached_panel(tokenizer, reference, prior):
    original=trial_cases(reference,tokenizer)
    for row in original:
        row['variant']='original'
    cases=[*original,*(value_swap(row,tokenizer) for row in original if row['failure_case'])]
    anchors=prior['arms']['opening_four']['rows']
    for case,result in zip(cases,anchors,strict=True):
        if (case['case']['dialogue'],case['order'],case['variant'],case['case']['values'])!=(
            result['dialogue'],result['order'],result['variant'],result['expected']
        ):
            raise ValueError('Bounded-cache panel does not match the prior phase experiment')
    return cases,anchors


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    torch.set_num_threads(2)
    assets={p:digest(p) for p in (args.checkpoint,*(MODEL / name for name in FILES),
            *(layer/name for layer in (args.layer22,args.layer24) for name in ('attention.pt','comparison.json')))}
    paths=(Path(__file__),Path('scripts/audit_spora_layer24_revision_trace.py'),
           Path('scripts/audit_spora_layer24_decode_phases.py'),Path('scripts/audit_spora_field_evidence_distance.py'),
           Path('scripts/audit_spora_layer24_recent.py'),args.phase/'result.json',
           *(root/name for root in (args.restaurant,args.cross_domain)
             for name in ('result.json','cases.json','layer22.json','layers22_24.json')),
           args.cross_domain/'contextual-rating-rescore.json')
    sources={**assets,**{p:digest(p) for p in paths}}
    prior=json.loads((args.phase/'result.json').read_text(encoding='utf-8'))
    previous_sources={Path(path).resolve():value for path,value in prior['sources'].items()}
    if any(previous_sources.get(p.resolve())!=sha for p,sha in assets.items()):
        raise ValueError('Prior phase used an incompatible model')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    sets={key:reference_cases(path,tokenizer,assets) for key,path in
          (('restaurant',args.restaurant),('hotel_attraction',args.cross_domain))}
    panel,anchors=cached_panel(tokenizer,args.cross_domain,prior)
    full_anchor={(row['dialogue'],row['order']):row['answer']['token_ids']
                 for row in anchors if row['variant']=='original'}
    print('arrangements',{name:sum(map(len,item[1])) for name,item in sets.items()},'bounded panel',len(panel),flush=True)

    base=load_full_streamed(stage_output_projection=True)
    rotary=base.model.rotary_emb
    runtime=load_integrated_runtime(args.checkpoint,base,MODEL,disposable_base=True)
    decoder=runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position<POSITIONS:
        extend_positions(decoder,rotary,POSITIONS)
    layers=load_recurrent_replacements(decoder,(args.layer22,args.layer24),assets[args.checkpoint])
    if tuple(layers)!=(22,24):
        raise ValueError('Expected the previously audited recurrent layers')
    identity=frozen_digest(runtime.organism,runtime.state)
    if identity!=prior['individual_sha256'] or any(item[3]!=identity for item in sets.values()):
        raise ValueError('The reference used another individual')
    layer=layers[24][1]
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    details, summary={},{}
    with using(layers,'recurrent'):
        for name,(cases,schedules,baseline,_) in sets.items():
            answers=[]
            for case,items in zip(cases,schedules,strict=True):
                outputs={}
                for order,history,question,ids in items:
                    trial={'case':case,'history':history,'question':question,'ids':ids}
                    answer=restored_reply(decoder,tokenizer,layer,trial,'full')
                    anchor=full_anchor.get((case['dialogue'],order))
                    if anchor is not None and answer['token_ids']!=anchor:
                        raise ValueError('Opening-window original controls did not reproduce')
                    outputs[order]=answer
                answers.append({'case':case,'outputs':outputs})
                print(name,case['dialogue'],sum(row['score']['passed'] for row in outputs.values()),
                      '/',len(outputs),flush=True)
            details[name]={**baseline,'opening':{'rows':answers,'summary':revision_metrics(answers)}}
            summary[name]={arm:data['summary'] for arm,data in details[name].items()}
            summary[name]['paired_vs_layer22']=improvements(baseline['layer22']['rows'],answers)
            summary[name]['paired_vs_layers22_24']=improvements(baseline['layers22_24']['rows'],answers)
            store_json(args.output/f'{name}.json',details[name])
            print(name,'totals',{arm:row['total'] for arm,row in summary[name].items() if 'total' in row},flush=True)
        bounded={}
        for mode in ('recent_only','evidence_and_recent'):
            rows=[]
            for trial,old in zip(panel,anchors,strict=True):
                answer=restored_reply(decoder,tokenizer,layer,trial,mode)
                rows.append({'dialogue':trial['case']['dialogue'],'order':trial['order'],'variant':trial['variant'],
                             'group':old['group'],'dense_passed':old['grade']['passed'],
                             'dense_token_ids':old['answer']['token_ids'],'answer':answer})
            bounded[mode]=rows
            print(mode,sum(r['answer']['score']['passed'] for r in rows),'/',len(rows),
                  'same tokens',sum(r['dense_token_ids']==r['answer']['token_ids'] for r in rows),flush=True)
    if identity!=frozen_digest(runtime.organism,runtime.state) or any(digest(p)!=sha for p,sha in sources.items()):
        raise ValueError('Frozen input or the original individual changed')
    store_json(args.output/'result.json',{'summary':summary,'bounded_panel':bounded,'recent':RECENT,
               'opening_queries':EARLY,'individual_sha256':identity,'sources':{str(p):h for p,h in sources.items()},
               'seconds':perf_counter()-start,'peak_cuda_bytes':torch.cuda.max_memory_allocated()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','layer22','layer24','restaurant','cross_domain','phase','output'):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
