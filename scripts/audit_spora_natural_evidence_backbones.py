"""Compare spoken Chinese selection evidence across genuine retained dialogue turns."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_fresh_dialogue import digest
from scripts.audit_spora_natural_confirmation_acts import utterance
from scripts.audit_spora_timl_frame_transfer import development_evidence
from scripts.benchmark_spora_recurrent_dialogue import extend_positions, using
from scripts.deepseek_local_baseline import MODEL, AutoTokenizer, torch
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest
from spora.research_recurrent_decode import load_recurrent_replacements


QUESTIONS = {
    'selection': (
        '当前用户是否明确表示要选择这个候选？',
        '仅根据当前发言，这个候选是否仍没有被明确选定？',
    ),
    'memory_update': (
        '当前发言是否明确授权更新长期记忆或有明确时限的记录？',
        '仅根据当前发言，是否还没有明确依据更新长期记忆或有明确时限的记录？',
    ),
}
VIEWS = ('full', 'mask_current', 'candidate_only')
ANSWERS = ('是', '否')


@dataclass(frozen=True)
class Case:
    source: str
    dialogue: str
    turn: str
    candidate: str
    expected: bool
    status: str
    context: str
    current: str
    kind: str = 'selection'


def crosswoz(archive, review):
    meta=json.loads(review.read_text(encoding='utf-8'))
    if digest(archive)!=meta['source_sha256']:
        raise ValueError('CrossWOZ review uses a different archive')
    with ZipFile(archive) as z:
        sessions=json.loads(z.read('val.json'))
    for row in meta['rows']:
        if row['task']!='explicit_choice' or row['review_status']!='provisional':
            continue
        turn, dialogue=row['turn'],row['dialogue']
        messages=sessions[dialogue]['messages']
        end=messages[turn]
        candidate=row['candidate']
        if end['role']!='usr' or turn not in row['evidence'] or all(
            candidate not in messages[i]['content'] for i in row['evidence']
        ):
            raise ValueError('CrossWOZ source evidence inconsistent')
        past='\n'.join(f'{"用户" if m["role"]=="usr" else "助手"}：{m["content"]}'
                       for m in messages[max(0,turn-2):turn])
        yield Case('crosswoz',dialogue,str(turn),candidate,row['label']=='entailment',
                   row['label'],past,end['content'])


def durecdial(archive, review):
    meta=json.loads(review.read_text(encoding='utf-8'))
    if digest(archive)!=meta['sha256']:
        raise ValueError('DuRecDial review uses a different archive')
    with ZipFile(archive) as z:
        rows=list(map(json.loads,z.open(meta['part'])))
    for item in meta['rows']:
        dialogue=str(item['line'])
        messages=list(map(utterance,rows[item['line']-1]['conversation']))
        candidates={c['source_turn']:''.join(c['title'].split()) for c in item['candidates']}
        for time,value in candidates.items():
            if value not in messages[time]:
                raise ValueError('A candidate is absent from the original recommendation')
        for row in item['targets']:
            turn=row['turn']
            correct_source=row['source']
            if (turn-correct_source)%2!=1 or correct_source>=turn:
                raise ValueError('Candidate does not precede the reviewed user turn')
            start=min(time for time in candidates if time<turn)
            past='\n'.join(f'{"用户" if (turn-index)%2==0 else "助手"}：{messages[index]}'
                           for index in range(start,turn))
            yield Case('durecdial',dialogue,str(turn),candidates[correct_source],row['act']=='choose',
                       row['act'],past,messages[turn])
            if row['act']=='choose':
                rejected=[p['source'] for p in item['targets']
                          if p['turn']<turn and p['act'] in ('reject','redirect') and p['source']!=correct_source]
                if len(rejected)==1:
                    yield Case('durecdial',dialogue,str(turn),candidates[rejected[0]],False,
                               'earlier_alternative',past,messages[turn])


def timl_source(root):
    commit, rows=development_evidence(root)
    for row in rows:
        text=row['turn_only']
        past=row['preceding_two'].removesuffix('\n当前发言：'+text)
        if past==text:
            past=''
        dialogue=row['turn'].split('__')[0]
        yield Case('timl',dialogue,row['turn'],'当前发言对应的这项用户记忆',row['expected'],
                   'update' if row['expected'] else 'hold',past,text,'memory_update')


def rendered(case, question, tokenizer, *, full):
    text='只依据可见对话，缺少明确依据时按没有表态处理。'
    if case.kind=='selection':
        text+='这里的选择是用户在对话里表达选择意向，不判断长期偏好。'
    text+=f'\n待核实事项：{case.candidate}\n'
    if full:
        text+=f'先前对话：\n{case.context}\n当前用户原话：{case.current}\n'
    text+=f'问题：{question}\n只回答「是」或「否」。'
    prefix=tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,
                                          add_generation_prompt=True)+'</think>\n\n'
    return prefix


def prompts(cases, tokenizer):
    answer_ids=[tokenizer.encode(word,add_special_tokens=False) for word in ANSWERS]
    filler=tokenizer.encode('空',add_special_tokens=False)
    if any(len(x)!=1 for x in (*answer_ids,filler)) or answer_ids[0]==answer_ids[1]:
        raise ValueError('Expected stable one-token forced answers and a one-token control marker')
    prepared=[]
    mark='当前用户原话：'
    for case in cases:
        data={view:[] for view in VIEWS}
        for question in QUESTIONS[case.kind]:
            text=rendered(case,question,tokenizer,full=True)
            begin=text.rindex(mark)+len(mark)
            end=begin+len(case.current)
            if text[begin:end]!=case.current:
                raise ValueError('Current user evidence is not verbatim in the prompt')
            encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
            full=encoded['input_ids']
            masked=full.copy()
            for i,(left,right) in enumerate(encoded['offset_mapping']):
                if left<end and right>begin:
                    masked[i]=filler[0]
            if masked==full:
                raise ValueError('User evidence was not covered by the matched-length control')
            data['full'].append(full)
            data['mask_current'].append(masked)
            data['candidate_only'].append(tokenizer.encode(rendered(case,question,tokenizer,full=False),
                                                           add_special_tokens=False))
        prepared.append(data)
    return prepared,[x[0] for x in answer_ids]


def evaluate(name, base, cases, prepared, answer_ids):
    started=perf_counter()
    weights=base.lm_head.weight[answer_ids].detach().to(device=base.device,dtype=torch.float32)
    results, cache=[], {}
    for case, data in zip(cases,prepared,strict=True):
        views={}
        for view, trials in data.items():
            scores=[]
            for i,ids in enumerate(trials):
                key=tuple(ids)
                if key not in cache:
                    tokens=torch.tensor([ids],device=base.device)
                    hidden=base.model(input_ids=tokens,use_cache=True).last_hidden_state[0,-1]
                    yes,no=(weights@hidden.float()).tolist()
                    cache[key]=yes-no
                scores.append(cache[key] if i==0 else -cache[key])
            views[view]={'support_margins':scores,'average':sum(scores)/len(scores)}
        results.append({'source':case.source,'dialogue':case.dialogue,'turn':case.turn,
                        'expect':case.expected,'status':case.status,'candidate':case.candidate,'views':views})

    counts={}
    for source in dict.fromkeys(c.source for c in cases):
        subset=[row for row in results if row['source']==source]
        by_source={}
        for view in VIEWS:
            counter=Counter()
            grouped=defaultdict(list)
            for row in subset:
                entry=row['views'][view]
                predicted=entry['average']>0.
                counter['total']+=1
                counter['exact']+=predicted==row['expect']
                counter['both_phrasings_correct']+=all((margin>0)==row['expect'] for margin in entry['support_margins'])
                counter['supported_positive']+=row['expect'] and predicted
                counter['positive']+=row['expect']
                counter['unsupported_positive']+=not row['expect'] and predicted
                grouped[row['dialogue'],row['turn']].append(row)
            distinct=[v for v in grouped.values() if any(x['expect'] for x in v) and any(not x['expect'] for x in v)]
            same_candidate=defaultdict(list)
            if source=='durecdial':
                for row in subset:
                    if row['status'] in ('ask','choose'):
                        same_candidate[row['dialogue'],row['candidate']].append(row)
            same_dialogue=[rows for rows in same_candidate.values() if {row['status'] for row in rows}=={'ask','choose'}]
            counter['paired_candidates']=len(distinct)
            counter['paired_candidates_ordered']=sum(
                min(x['views'][view]['average'] for x in group if x['expect'])>
                max(x['views'][view]['average'] for x in group if not x['expect'])
                for group in distinct
            )
            counter['later_choice_pairs']=len(same_dialogue)
            counter['choice_above_prior_ask']=sum(
                min(x['views'][view]['average'] for x in group if x['status']=='choose')>
                max(x['views'][view]['average'] for x in group if x['status']=='ask')
                for group in same_dialogue
            )
            by_source[view]=dict(counter)
        counts[source]=by_source
    print(name,{source:{view:(m['exact'],m['total'],m['paired_candidates_ordered'],m['choice_above_prior_ask'])
                       for view,m in entries.items()} for source,entries in counts.items()},flush=True)
    return {'summary':counts,'rows':results,'seconds':perf_counter()-started,'unique_forward':len(cache)}


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    torch.set_num_threads(2)
    paths=(args.checkpoint,Path(__file__),Path('scripts/audit_spora_timl_frame_transfer.py'),
           args.crosswoz,args.crosswoz_review,args.durecdial,args.durecdial_review,args.timl/'source.json',
           *(MODEL/name for name in FILES),
           *(directory / name for directory in args.layers for name in ('attention.pt','comparison.json')))
    sources={path:digest(path) for path in paths}
    cases=[*crosswoz(args.crosswoz,args.crosswoz_review),*durecdial(args.durecdial,args.durecdial_review),
           *timl_source(args.timl)]
    identities={(c.source,c.dialogue,c.turn,c.candidate) for c in cases}
    if len(identities)!=len(cases):
        raise ValueError('A scored source claim is duplicated')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    prepared,labels=prompts(cases,tokenizer)
    longest=max(len(p) for row in prepared for form in row.values() for p in form)
    print('source claims',Counter(c.source for c in cases),'longest',longest,flush=True)
    base=load_full_streamed(stage_output_projection=True)
    base.eval().requires_grad_(False)
    rotary=base.model.rotary_emb
    arms={'native':evaluate('native',base,cases,prepared,labels)}
    runtime=load_integrated_runtime(args.checkpoint,base,MODEL,disposable_base=True)
    decoder=runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < longest:
        extend_positions(decoder,rotary,longest)
    identity=frozen_digest(runtime.organism,runtime.state)
    replacements=load_recurrent_replacements(decoder,args.layers,sources[args.checkpoint])
    if tuple(replacements)!=(19,22):
        raise ValueError('Unexpected recurrent replacement layers')
    arms['parent']=evaluate('parent',base,cases,prepared,labels)
    with using({22:replacements[22]},'recurrent'):
        arms['layer22']=evaluate('layer22',base,cases,prepared,labels)
    with using(replacements,'recurrent'):
        arms['layers19_22']=evaluate('layers19_22',base,cases,prepared,labels)
    if identity!=frozen_digest(runtime.organism,runtime.state) or any(digest(p)!=h for p,h in sources.items()):
        raise ValueError('A frozen source or the original individual changed')
    store_json(args.output/'result.json',{'arms':arms,'sources':{str(p):h for p,h in sources.items()},
               'longest_prompt_tokens':longest,'labels':labels,'individual_sha256':identity,
               'seconds':perf_counter()-started,'peak_cuda_bytes':torch.cuda.max_memory_allocated()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','crosswoz','crosswoz_review','durecdial','durecdial_review','timl','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
