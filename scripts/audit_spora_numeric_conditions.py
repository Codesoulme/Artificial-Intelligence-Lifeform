"""Compare scoped fixed-point rating checks with a frozen-backbone numerical readout."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_action_candidate_binding import (
    ARCHIVE_HASHES, FILES, MODEL, SEEDS, AutoTokenizer, capture, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_condition_evidence import ConditionStatus as Status
from spora.research_numeric_conditions import NumericConditionState, NumericInterval


NUMBER = r'\d+(?:\.\d+)?'
SELECT_MIN = (
    re.compile(rf'({NUMBER})\s*分\s*(?:及以上|或以上|以上)'),
    re.compile(rf'(?:至少|不低于|不小于)\s*({NUMBER})\s*分'),
)
SELECT_SCORE = re.compile(rf'评分(?:数值)?\s*(?:大概|大约|约|为|是|有|在)?\s*({NUMBER})\s*分?')
# The extraction route additionally recognizes strict and bounded conditions,
# and explicitly keeps approximations unresolved.
MINIMUM = re.compile(
    rf'(?:(?P<before>至少|不低于|不小于|高于|大于|超过)\s*(?P<a>{NUMBER})\s*分'
    rf'|(?P<b>{NUMBER})\s*分\s*(?P<after>及以上|或以上|以上))'
)
SCORE = re.compile(
    rf'评分(?:数值)?\s*(?:为|是|有|在)?\s*(?P<approx>大概|大约|约)?\s*(?P<low>{NUMBER})\s*分?'
    rf'(?:\s*(?:到|至|[-－—~～])\s*(?P<high>{NUMBER})\s*分?)?'
)
PREFERENCE = re.compile(r'最好|尽量|优先|更希望|理想')
MANDATORY = re.compile(r'必须|硬性|一律|最低要求')
UNKNOWN_RATING = re.compile(r'查不到评分|未查到评分|没有评分|没(?:有)?查到评分|评分[^，。；]{0,8}(?:未知|没查到|未确认)')


def units(value):
    amount=Decimal(str(value))*1000
    if not 0<=amount<=5000 or amount!=amount.to_integral_value():
        raise ValueError('Rating must be a normalized value from zero to five')
    return int(amount)


def requirement(text):
    matches=list(MINIMUM.finditer(text))
    try:
        possible={(units(match.group('a') or match.group('b')),
                   match.group('before') not in ('高于','大于','超过')) for match in matches}
    except ValueError:
        return None
    if len(possible)!=1:
        return None
    match=matches[0]
    first = max(text.rfind(ch,0,match.start()) for ch in '，。；,。')
    after = min((i for i in range(match.end(),len(text)) if text[i] in '，。；,。'),default=len(text))
    local=text[first+1:after]
    if not re.search(r'评分|打分|评价分数',local):
        follows=bool(re.match(r'\s*(?:的)?(?:高档型|经济型|舒适型|豪华型)?(?:酒店|宾馆|餐馆|餐厅|景点)',
                              text[match.end():after]))
        time_related=bool(re.search(r'步行|耗时|用时|时长|分钟',local))
        if not follows or time_related:
            return None
    prefer=bool(PREFERENCE.search(local))
    must=bool(MANDATORY.search(local))
    force='preference' if prefer and not must else 'mandatory' if must and not prefer else 'unspecified'
    return (*possible.pop(),force)


def candidate_score(report, chosen, candidates):
    pointers=sorted((entry.start(),entry.end(),candidate)
                    for candidate in sorted(set(candidates),key=lambda name:(-len(name),name))
                    for entry in re.finditer(re.escape(candidate),report))
    pointers=[item for item in pointers if not any(other[0]<=item[0]<item[1]<=other[1]
                                                  and other[:2]!=item[:2] for other in pointers)]
    selected=[i for i,(_,_,name) in enumerate(pointers) if name==chosen]
    spans=[report[pointers[i][1]:pointers[i+1][0] if i+1<len(pointers) else len(report)]
           for i in selected]
    if any(UNKNOWN_RATING.search(span) for span in spans):
        return None
    readings=[(span,match) for span in spans for match in SCORE.finditer(span)]
    if len(readings)!=1 or readings[0][1]['approx']:
        return None
    span,reading=readings[0]
    ending=span[reading.end():].lstrip()
    if ending.startswith('左右'):
        return None
    above=ending.startswith(('及以上','或以上','以上'))
    below=ending.startswith(('及以下','或以下','以下'))
    if reading['high'] and (above or below):
        return None
    try:
        lower=units(reading['low'])
        if above:
            return NumericInterval(lower,5000)
        if below:
            return NumericInterval(0,lower)
        return NumericInterval(lower,units(reading['high'] or reading['low']))
    except ValueError:
        return None


def corpus(root):
    files={name:root/f'{name}.json.zip' for name in ARCHIVE_HASHES}
    rows=[]
    for split,path in files.items():
        if sha(path)!=ARCHIVE_HASHES[split]:
            raise ValueError(f'Unexpected {split} dataset')
        with ZipFile(path) as archive:
            docs=json.loads(archive.read(f'{split}.json'))
        for key,item in docs.items():
            messages=item['messages']
            for i,(user,response) in enumerate(zip(messages,messages[1:]),1):
                if user['role']!='usr' or response['role']!='sys':
                    continue
                question,answer=user['content'],response['content']
                minima={Decimal(value) for form in SELECT_MIN for value in form.findall(question)}
                names={(domain,value) for act,domain,field,value in response['dialog_act']
                       if act=='Inform' and field=='名称' and value in answer}
                if len(minima)!=1 or len(names)!=1:
                    continue
                domain,name=next(iter(names))
                if not any(act=='Inform' and domain==current and field=='评分'
                           for act,current,field,_ in user['dialog_act']):
                    continue
                numbers={Decimal(score) for score in SELECT_SCORE.findall(answer[answer.index(name):])
                         if Decimal(score)<=5}
                if len(numbers)!=1:
                    continue
                try:
                    minimum,score=units(minima.pop()),units(numbers.pop())
                except ValueError:
                    continue
                rows.append(dict(split=split,reference=f'{split}/{key}/{i}',domain=domain,candidate=name,
                                 question=question,answer=answer,threshold=minimum,score=score,
                                 accepted=score>=minimum))
    return rows,files


def fixed_decision(row):
    condition=requirement(row['question'])
    observed=candidate_score(row['answer'],row['candidate'],[row['candidate']])
    if condition is None or observed is None:
        return Status.UNKNOWN,condition,observed
    state=NumericConditionState(1,1)
    state.record(0,0,observed,1)
    verdict=state.check_minimum(0,0,condition[0],inclusive=condition[1])
    return verdict,condition,observed


def switched_corpus(test):
    rows=[]
    for row in test:
        threshold=row['threshold']
        if not 0<threshold<=5000:
            continue
        for expected,score in ((False,threshold-100),(True,threshold)):
            if score<0:
                continue
            amount=Decimal(score)/1000
            evidence=f"{row['candidate']}，评分为{amount}分。"
            rows.append(dict(row,split='contrast',reference=f"{row['reference']}/{expected}",
                             answer=evidence,score=score,accepted=expected))
    return rows


class RatingComparisonHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,40),nn.GELU(),nn.Linear(40,2))

    def forward(self,x):
        return self.layers(x)


def fit(features,expected,indices,seed,path):
    torch.manual_seed(seed)
    random=torch.Generator().manual_seed(seed)
    head=RatingComparisonHead(features.shape[-1])
    optimizer=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.04)
    indices=torch.tensor(indices)
    for _ in range(180):
        batch=indices[torch.randint(len(indices),(24,),generator=random)]
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(head(features[batch]),expected[batch])
        loss.backward()
        optimizer.step()
    atomic_save(head.state_dict(),path)
    restored=RatingComparisonHead(features.shape[-1])
    restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        scores=restored(features)
        if not torch.equal(scores,head(features)):
            raise ValueError('Reload changed learned comparisons')
    return scores.softmax(dim=-1)[:,1]


def calibrate(rows, probabilities):
    validation=[(row,float(score)) for row,score in zip(rows,probabilities,strict=True) if row['split']=='val']
    scores=sorted({score for _,score in validation})
    options=[.5,*((a+b)/2 for a,b in zip(scores,scores[1:]) if a+b>=1.),1.]
    def rank(cutoff):
        unsafe=sum(not row['accepted'] and score>cutoff for row,score in validation)
        correct=sum(row['accepted'] and score>cutoff for row,score in validation)
        return -unsafe,correct,-cutoff
    return max(options,key=rank)


def numeric_results(rows, raw):
    modes=('learned','learned_guarded','fixed')
    verdicts={}; details=[]
    complete={mode:{} for mode in modes}
    guarded=calibrate(rows,raw)
    for row,margin in zip(rows,raw,strict=True):
        split=row['split']
        if split=='train':
            continue
        truth=Status.VERIFIED if row['accepted'] else Status.DENIED
        exact,requirement_info,observed=fixed_decision(row)
        p=float(margin)
        decisions={
            'learned':Status.VERIFIED if p>.5 else Status.DENIED,
            'learned_guarded':Status.VERIFIED if p>guarded else Status.UNKNOWN if p>.5 else Status.DENIED,
            'fixed':exact,
        }
        for tag,outcome in decisions.items():
            stats=verdicts.setdefault(tag,{}).setdefault(split,Counter(rows=0,met=0,below=0,correct=0,
                false_pass=0,missed_met=0,unresolved=0))
            stats.update(rows=1,met=int(row['accepted']),below=int(not row['accepted']),
                         correct=int(truth==outcome),false_pass=int(truth==Status.DENIED and outcome==Status.VERIFIED),
                         missed_met=int(truth==Status.VERIFIED and outcome!=Status.VERIFIED),
                         unresolved=int(outcome==Status.UNKNOWN))
            if split=='contrast':
                group=row['reference'].rsplit('/',1)[0]
                complete[tag].setdefault(group,[]).append(outcome==truth)
        details.append(dict(**row,observed=[observed.lower,observed.upper] if observed else None,
                            requirement=requirement_info,p_model=p,predicted={tag:int(outcome) for tag,outcome in decisions.items()}))
    groups={tag:dict(correct=sum(len(flags)==2 and all(flags) for flags in pairs.values()),count=len(pairs))
            for tag,pairs in complete.items()}
    return dict(summary=verdicts,details=details,threshold=guarded,pairs=groups)


def isolated_context_cases(snapshot):
    names=('白榆旅馆','青杏旅馆')
    threshold=4500
    samples=(
        ('白榆旅馆评分是4.4分，青杏旅馆评分是4.8分。',names[0],Status.DENIED),
        ('白榆旅馆评分是4.4分，青杏旅馆评分是4.8分。',names[1],Status.VERIFIED),
        ('白榆旅馆没有查到评分，青杏旅馆评分4.8分。',names[0],Status.UNKNOWN),
        ('白榆旅馆评分4.4至4.6分，青杏旅馆评分4.8分。',names[0],Status.UNKNOWN),
        ('白榆旅馆评分约4.5分，青杏旅馆评分4.8分。',names[0],Status.UNKNOWN),
        ('白榆旅馆评分4.5分以上，青杏旅馆评分4.8分。',names[0],Status.VERIFIED),
    )
    checks=[]
    state=NumericConditionState(2,2)
    for line,candidate,truth in samples:
        interval=candidate_score(line,candidate,names)
        result=interval.minimum(threshold) if interval else Status.UNKNOWN
        if truth!=result:
            raise ValueError(f'Unexpected scope for {line!r}')
        checks.append(dict(answer=line,candidate=candidate,result=int(result)))
    state.record(0,0,NumericInterval(4500,4500),3)
    state.record(1,0,NumericInterval(4100,4100),3)
    state.record(0,1,NumericInterval(4800,4800),3)
    state.unverified(0,0,7)
    atomic_save(state.state_dict(),snapshot)
    restored=NumericConditionState(2,2)
    restored.load_state_dict(torch.load(snapshot,map_location='cpu',weights_only=True))
    expected=(Status.UNKNOWN,Status.VERIFIED,Status.DENIED,Status.VERIFIED)
    result=(restored.check_minimum(0,0,threshold),
            restored.check_minimum(0,0,threshold,fresh=False),
            restored.check_minimum(1,0,threshold),
            restored.check_minimum(0,1,threshold))
    if expected!=result or restored.record(0,0,NumericInterval(4700,4700),6):
        raise ValueError('Numeric state leaked or ignored verification freshness')
    restored.record(0,0,NumericInterval(4300,4300),8)
    if restored.check_minimum(0,0,threshold)!=Status.DENIED:
        raise ValueError('New score did not replace old evidence')
    return dict(scoped=checks,checkpoint_pass=True,stale_rejected=True,correction_pass=True)


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    begin=perf_counter()
    torch.set_num_threads(2)
    all_rows,archives=corpus(args.crosswoz)
    reference=args.previous/'result.json'
    prior=json.loads(reference.read_text(encoding='utf-8'))
    weights=(args.checkpoint,*(MODEL/name for name in FILES),
             *(path/name for path in args.layers for name in ('attention.pt','comparison.json')))
    keys=(*weights,*archives.values(),reference,Path(__file__),
          Path(__file__).parents[1]/'spora/research_numeric_conditions.py',
          Path(__file__).parents[1]/'spora/research_evidence_qualification.py')
    hashes={p:sha(p) for p in keys}
    expected_paths={Path(path).resolve():checksum for path,checksum in prior['sources'].items()}
    if any(expected_paths.get(p.resolve())!=hashes[p] for p in weights):
        raise ValueError('Backbone is not the audited two-layer candidate')
    train=[]
    untrained=[row for row in all_rows if row['split']!='train']
    known={(row['question'],row['answer']) for row in untrained}
    for accepted in (False,True):
        subset=[row for row in all_rows if row['split']=='train' and row['accepted']==accepted
                and (row['question'],row['answer']) not in known]
        train.extend(sorted(subset,key=lambda row:sha256(row['reference'].encode()).digest())[:100])
    rows=train+untrained+switched_corpus([row for row in untrained if row['split']=='test'])
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=load_full_streamed(stage_output_projection=True)
    runtime=load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    identity=frozen_digest(runtime.organism,runtime.state)
    if identity!=prior['individual_sha256']:
        raise ValueError('Original individual changed')
    layers=load_recurrent_replacements(runtime.decoder.eval().requires_grad_(False),args.layers,hashes[args.checkpoint])
    if tuple(layers)!=(19,22):
        raise ValueError('Expected the established two replacements')
    inputs=[dict(text=f"询问：{row['question']}\n答复：{row['answer']}\n这项评分达到最低值吗？") for row in rows]
    with using(layers,'recurrent'):
        captured,present,_=capture(model,tokenizer,inputs)
    lengths=present.sum(1)
    features=torch.cat((captured.sum(1)/lengths[:,None],captured[torch.arange(len(rows)),lengths-1]),dim=-1)
    expected=torch.tensor([int(row['accepted']) for row in rows])
    args.output.mkdir(parents=True)
    saved=[args.output/f'ratings-{seed}.pt' for seed in SEEDS]
    probs=torch.stack([fit(features,expected,list(range(len(train))),seed,filename)
                       for seed,filename in zip(SEEDS,saved,strict=True)]).mean(0)
    result=numeric_results(rows,probs)
    state=args.output/'numeric-state.pt'
    scope=isolated_context_cases(state)
    if identity!=frozen_digest(runtime.organism,runtime.state) or any(sha(path)!=v for path,v in hashes.items()):
        raise ValueError('An audited input or individual changed')
    store_json(args.output/'result.json',
               dict(results=result,scope=scope,census=Counter(row['split'] for row in all_rows),
                    rows=Counter(row['split'] for row in rows),individual_sha256=identity,
                    sources={str(path):checksum for path,checksum in hashes.items()},
                    heads={path.name:sha(path) for path in (*saved,state)},seconds=perf_counter()-begin))
    print(result['summary'],result['pairs'],scope,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','crosswoz','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
