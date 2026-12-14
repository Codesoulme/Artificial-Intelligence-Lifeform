"""Compare direct and factored admission on matched Chinese commitment cases."""

import argparse
from collections import Counter
from enum import IntEnum
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F

from scripts.audit_spora_decision_events import (
    BRANCHES, FILES, MODEL, SEEDS, AutoTokenizer, DecisionEventHead, Event, authored_cases,
    case, decode, features_for, frozen_digest, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, natural_cases, proposed, sha, torch, using, views,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_choice_admission import ChoiceAdmissionReadout


class Evidence(IntEnum):
    NONE = 0
    PENDING = 1
    CONFIRMED = 2
    CONTRADICTED = 3
    OTHER_CANDIDATE = 4


# Each pair changes the earlier evidence and preserves the final full proposal.
# Confirmation is asserted by the user in the scenario, not supplied as a model feature.
TRAIN_PAIRS = (
    ('{b}的空位要等工作人员确认', '{b}的空位已经得到工作人员确认',
     '这个前提过了我就订{b}吧', Evidence.PENDING),
    ('{b}是否免费还没有消息', '{b}的门票确定免费',
     '刚说的要求属实我们就选{b}', Evidence.PENDING),
    ('{b}说停车位已经满了', '{b}说还可以停车',
     '达到刚才的要求我才选定{b}', Evidence.CONTRADICTED),
    ('{a}这家证实能接待五人', '{b}这家证实能接待五人',
     '符合这一条我就改成{b}', Evidence.OTHER_CANDIDATE),
    ('要是{b}能带宠物的话', '现在确认{b}能带宠物',
     '按这个条件我就改订{b}', Evidence.PENDING),
    ('{a}的无障碍房有空位', '{b}的无障碍房有空位',
     '那个条件满足我就决定去{b}', Evidence.OTHER_CANDIDATE),
    ('{b}所需的设备没开放', '{b}所需的设备已开放',
     '上面一项没问题我就决定选择{b}', Evidence.CONTRADICTED),
    ('是否允许{b}留到晚上还要等通知', '已经拿到{b}可以留到晚上的通知',
     '等这个条件确定我就定下{b}', Evidence.PENDING),
)
VAL_PAIRS = (
    ('上台需要许可，{b}的许可还未给出', '上台需要许可，{b}的许可已经给出',
     '上述要求达到就确定使用{b}', Evidence.PENDING),
    ('确认{a}有替补房间', '确认{b}有替补房间',
     '这个要求能兑现我就换到{b}', Evidence.OTHER_CANDIDATE),
)
TEST_PAIRS = (
    ('我要等{b}同意延期才行，目前还不知道答复', '延期的事成了，{b}也同意了',
     '那一关过了这一回我就选{b}', Evidence.PENDING),
    ('{b}这边查过了，电梯今天停运', '{b}这边查过了，电梯今天开放',
     '只有刚才那条过关这次才改用{b}吧', Evidence.CONTRADICTED),
    ('检查过了，能提供五个座的是{a}', '检查过了，能提供五个座的是{b}',
     '证实这一点我最后就挑{b}', Evidence.OTHER_CANDIDATE),
    ('还在等{b}回我能不能容纳六个人', '{b}回我了，可以容纳六个人',
     '上一项得到肯定答复我才决定换到{b}', Evidence.PENDING),
    ('消息是{a}对小动物友好', '消息是{b}对小动物友好',
     '如上面的要求已落实最后就切换到{b}吧', Evidence.OTHER_CANDIDATE),
    ('{b}说店里暂时无法提供那件东西', '{b}说店里可以提供那件东西',
     '刚说的要求得到落实我就拍板订{b}', Evidence.CONTRADICTED),
)
FRESH = (
    ('10987',20,('北京美第奇精选酒店',),'还是选北京美第奇精选酒店吧',None),
    ('5843',24,('北京百富怡大酒店',),'那我还是选择北京百富怡大酒店',None),
    ('12000',8,('卧龙公园',),'就去卧龙公园吧',None),
    ('8784',6,('北京天伦王朝酒店','北京都季商旅酒店','北京饭店','北京首都宾馆'),'',None),
    ('8128',6,('故宫','恭王府','天安门广场','前门大街'),'',None),
    ('7882',6,('聚宝源(牛街总店)',),'',None),
)


def clause_index(item, turn, phrase):
    text=item['turns'][turn]
    if text.count(phrase)!=1:
        raise ValueError(f'{item["label"]}: an annotation phrase does not resolve uniquely')
    start=text.index(phrase)
    index,=(i for i,(t,left,right,*_) in enumerate(item['clauses']) if t==turn and left<=start<right)
    return index


def annotate(item, *, pending=None, evidence=None, pair=None):
    item['proposal']={i for i,clause in enumerate(item['clauses']) if clause[3]==Event.PICK}
    if pending is not None:
        item['proposal'].add(clause_index(item,*pending))
    if evidence:
        turn,phrase,kind=evidence
        item['evidence']={clause_index(item,turn,phrase):kind}
    else:
        item['evidence']={}
    item['pair']=pair
    return item


def paired():
    output=[]
    for part,forms in (('train',TRAIN_PAIRS),('val',VAL_PAIRS),('paired',TEST_PAIRS)):
        names=BRANCHES['contrast' if part=='paired' else part]
        for identity,(a,b) in enumerate(names):
            for form,(pending,confirmed,tail,kind) in enumerate(forms):
                tail=tail.format(a=a,b=b)
                group=f'{part}/condition/{identity}/{form}'
                for outcome in (False,True):
                    setup=(confirmed if outcome else pending).format(a=a,b=b)
                    marks=((1,tail,Event.PICK,b),) if outcome else ()
                    item=case(part,f'{group}/{outcome}',(f'{setup}。',f'{tail}。'),(a,b),marks,a,None,b if outcome else a)
                    output.append(annotate(item,pending=(1,tail),
                        evidence=(0,setup.split('，')[-1],Evidence.CONFIRMED if outcome else kind),
                        pair=(group,outcome)))
    return output


def build(crosswoz,music):
    originals,archives=natural_cases(crosswoz,music)
    rows=[annotate(item) for item in originals]
    for item in authored_cases():
        form=int(item['label'].rsplit('/',1)[1])
        part=item['split']
        pending_form=7 if part=='train' else 5
        confirmed_form=pending_form+1
        marker=None
        if form in (pending_form,confirmed_form):
            split=item['turns'][0].split('，',1)
            marker=(0,split[0],Evidence.PENDING if form==pending_form else Evidence.CONFIRMED)
            pending=(0,split[1].strip('。'))
        else:
            pending=None
        rows.append(annotate(item,pending=pending,evidence=marker))
    with ZipFile(archives['test']) as source:
        data=json.loads(source.read('test.json'))
    used={(str(item['label']).split('/')[1], str(item['label']).split('/')[2])
          for item in originals if item['split']=='test'}
    for dialogue,turn,names,phrase,initial in FRESH:
        if (dialogue,str(turn)) in used:
            raise ValueError('A fresh case reused a scored turn')
        excerpt=data[dialogue]['messages']
        text=excerpt[turn]['content']
        earlier=' '.join(entry['content'] for entry in excerpt[:turn] if entry['role']=='sys')
        if excerpt[turn]['role']!='usr' or any(name not in earlier for name in names):
            raise ValueError('Reviewed candidate is absent from earlier recommendations')
        target=names[0] if phrase else None
        marks=((0,phrase,Event.PICK,target),) if phrase else ()
        rows.append(annotate(case('fresh',f'fresh/{dialogue}/{turn}',(text,),names,marks,initial,None,target)))
    rows+=paired()
    return rows,archives


def labels(cases, targets):
    proposals=torch.zeros_like(targets,dtype=torch.bool)
    evidence=torch.zeros_like(targets)
    pair_index={}
    for i,item in enumerate(cases):
        for k in item['proposal']:
            proposals[i,k]=True
        for k,kind in item['evidence'].items():
            evidence[i,k]=int(kind)
        if item['pair'] and item['split']=='train':
            group,outcome=item['pair']
            position,=item['proposal']
            pair_index.setdefault(group,{})[outcome]=(i,position)
    pairs=torch.tensor([[members[False],members[True]] for members in pair_index.values()])
    return proposals,evidence,pairs


def binary_loss(scores,target,selected,weight):
    if not selected.any():
        return scores.sum()*0
    return F.binary_cross_entropy_with_logits(scores[selected],target[selected].float(),
                                              pos_weight=scores.new_tensor(weight))


def admission_score(values, mode):
    direct,proposed_score,eligible,_=values
    return direct if mode=='direct' else torch.minimum(proposed_score,eligible)


def fit(x, targets, proposals, evidence, pairs, indices, seed, path, mode):
    torch.manual_seed(seed)
    order=torch.Generator().manual_seed(seed)
    pairing=torch.Generator().manual_seed(seed+100)
    indices=torch.tensor(indices)
    model=ChoiceAdmissionReadout(x.shape[-1],len(Evidence))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.04)
    for _ in range(225):
        take=indices[torch.randint(len(indices),(24,),generator=order)]
        values=model(x[take])
        valid=targets[take]!=-100
        actual=targets[take]==Event.PICK
        if mode=='direct':
            loss=binary_loss(values[0],actual,valid,3.)
        else:
            marked=proposals[take]
            loss=(binary_loss(values[1],marked,valid,2.8)
                  + binary_loss(values[2],actual,valid & marked,1.)
                  + .35*F.cross_entropy(values[3][valid],evidence[take][valid],
                                        weight=x.new_tensor([1.,2.,2.,2.,2.])))
            if mode=='paired':
                sampled=pairs[torch.randint(len(pairs),(10,),generator=pairing)]
                row=sampled[:,:,0].flatten()
                clause=sampled[:,:,1].flatten()
                eligible=model(x[row])[2][torch.arange(len(row)),clause].reshape(-1,2)
                loss=loss+.45*F.softplus(1.0+eligible[:,0]-eligible[:,1]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    atomic_save(model.state_dict(),path)
    restored=ChoiceAdmissionReadout(x.shape[-1],len(Evidence))
    restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        scores=restored(x)
        if not all(torch.equal(a,b) for a,b in zip(scores,model(x),strict=True)):
            raise ValueError('Reload changed a score')
    return scores


def combine(cases, scores, old_events, defer_cut):
    output=[]
    for i,(item,previous) in enumerate(zip(cases,old_events,strict=True)):
        choices={}
        for where,event,target,margin in previous:
            if event!=Event.PICK and margin>defer_cut:
                choices[tuple(where)]=(event,target,margin)
        for k,clause in enumerate(item['clauses']):
            if len(clause[4])==1:
                key=tuple(clause[:3])
                if key in choices:
                    # Preserve the previous withdrawal detector; do not let a new selector
                    # reinterpret an admitted deferral for the same evidence.
                    continue
                choices[key]=(Event.PICK,clause[4][0],float(scores[i,k]))
        output.append([(where,*choices[where]) for where in sorted(choices)])
    return output


def calibrate(cases, combined, defer):
    cal=[(case,events) for case,events in zip(cases,combined,strict=True) if case['split']=='val']
    logits=sorted({score for _,events in cal for _,kind,_,score in events if kind==Event.PICK})
    thresholds=[logits[0]-1.,*((a+b)/2 for a,b in zip(logits,logits[1:])),logits[-1]+1.]
    def grade(cutoff):
        verdicts=[(item,decode(item,events,cutoff,defer)[0]) for item,events in cal]
        active=sum(pred is not None and pred!=item['expected'] for item,pred in verdicts)
        cleared=sum(pred is None and item['initial'] is not None and item['expected']==item['initial']
                    for item,pred in verdicts)
        correct=sum(pred==item['expected'] for item,pred in verdicts)
        return -active-cleared,correct,-active,cutoff
    return max(thresholds,key=grade)


def group_results(cases, results, scores):
    groups={}
    details=[]
    for i,(item,(current,events)) in enumerate(zip(cases,results,strict=True)):
        if item['split'] not in ('paired','fresh'):
            continue
        observed=dict(label=item['label'],turns=item['turns'],expected=item['expected'],current=current,
                      initial=item['initial'],events=events)
        if item['pair']:
            group,outcome=item['pair']
            position,=item['proposal']
            observed['condition_met']=outcome
            observed['score']=float(scores[i,position])
            groups.setdefault(group,{})[outcome]=observed
        details.append(observed)
    new_choices=[row for row in details if row.get('condition_met') is True]
    negatives=[row for row in details if row.get('condition_met') is False]
    fresh=[row for row in details if row['label'].startswith('fresh/')]
    return dict(pairs=len(groups),both_correct=sum(all(row['current']==row['expected'] for row in pair.values())
                                                  for pair in groups.values()),
                supported_ranked_higher=sum(pair[True]['score']>pair[False]['score'] for pair in groups.values()),
                supported_correct=sum(row['current']==row['expected'] for row in new_choices),
                premature=sum(row['current']!=row['initial'] for row in negatives),
                fresh_correct=sum(row['current']==row['expected'] for row in fresh),details=details)


@torch.inference_mode()
def former_head(x, before, record):
    scores=[]
    for seed in SEEDS:
        path=before/f'recurrent-{seed}.pt'
        if sha(path)!=record['heads'][path.name]:
            raise ValueError('Previous event head changed')
        head=DecisionEventHead(x.shape[-1],recurrent=True)
        head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        scores.append(head(x))
    return torch.stack(scores).mean(0)


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started=perf_counter()
    torch.set_num_threads(2)
    cases,archives=build(args.crosswoz,args.music)
    reference=args.previous/'result.json'
    old=json.loads(reference.read_text(encoding='utf-8'))
    weights=(args.checkpoint,*(MODEL/name for name in FILES),
             *(root/name for root in args.layers for name in ('attention.pt','comparison.json')))
    files=(*archives.values(),*weights,args.music,reference,Path(__file__),
           Path(__file__).parents[1]/'spora/research_choice_admission.py')
    digests={path:sha(path) for path in files}
    known={Path(path).resolve():checksum for path,checksum in old['sources'].items()}
    if any(known.get(path.resolve())!=digests[path] for path in weights):
        raise ValueError('PIN mismatch for encoder')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=load_full_streamed(stage_output_projection=True)
    runtime=load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    decoder=runtime.decoder.eval().requires_grad_(False)
    individual=frozen_digest(runtime.organism,runtime.state)
    if individual!=old['individual_sha256']:
        raise ValueError('Individual differs from previous experiment')
    layers=load_recurrent_replacements(decoder,args.layers,digests[args.checkpoint])
    if tuple(layers)!=(19,22):
        raise ValueError('Expected the previous two recurrent replacements')
    with using(layers,'recurrent'):
        x,targets,unique=features_for(model,tokenizer,cases)
    args.output.mkdir(parents=True)
    proposal,evidence,pairs=labels(cases,targets)
    training=[i for i,case in enumerate(cases) if case['split']=='train']
    previous=former_head(x,args.previous,old)
    old_events=proposed(cases,previous)
    defer=old['arms']['recurrent']['defer']
    arms,saved={},{}
    def record(tag, threshold, scores, events, roles=None):
        predictions=[decode(case,output,threshold,defer) for case,output in zip(cases,events,strict=True)]
        arms[tag]=dict(threshold=threshold,groups=group_results(cases,predictions,scores),
                       controls=views(cases,predictions),evidence=roles)
        print(tag,{k:v for k,v in arms[tag]['groups'].items() if k!='details'},
              {k:v['counts'] for k,v in arms[tag]['controls'].items()},flush=True)
    record('previous',old['arms']['recurrent']['pick'],previous[...,1]-previous[...,0],old_events)
    for mode in ('direct','factored','paired'):
        paths=[args.output/f'{mode}-{seed}.pt' for seed in SEEDS]
        runs=[fit(x,targets,proposal,evidence,pairs,training,seed,path,mode)
              for seed,path in zip(SEEDS,paths,strict=True)]
        saved.update({path.name:sha(path) for path in paths})
        ensemble=[torch.stack(values).mean(0) for values in zip(*runs,strict=True)]
        scores=admission_score(ensemble,mode)
        events=combine(cases,scores,old_events,defer)
        threshold=calibrate(cases,events,defer)
        role_ok=Counter()
        for i,item in enumerate(cases):
            if item['split']=='paired':
                for k,role in item['evidence'].items():
                    role_ok.update(total=1,correct=int(int(ensemble[3][i,k].argmax())==role))
        record(mode,threshold,scores,events,role_ok)
    if individual!=frozen_digest(runtime.organism,runtime.state) or any(sha(path)!=val for path,val in digests.items()):
        raise ValueError('An experiment input or original individual changed')
    store_json(args.output/'result.json',
               dict(arms=arms,rows=Counter(case['split'] for case in cases),unique=unique,heads=saved,
                    sources={str(path):value for path,value in digests.items()},individual_sha256=individual,
                    seconds=perf_counter()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','crosswoz','music','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
