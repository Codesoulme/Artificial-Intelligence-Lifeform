"""Train and audit conditioned constraint strength, then replay numeric choices."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_action_candidate_binding import (
    ARCHIVE_HASHES, FILES, MODEL, SEEDS, AutoTokenizer, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.audit_spora_evidence_qualification import encode
from scripts.audit_spora_numeric_conditions import candidate_score, requirement, units
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_numeric_conditions import NumericInterval
from spora.research_numeric_preference import CandidateVerdict as Verdict, NumericPreferenceState, RequirementStrength as Strength


U,P,M=Strength.UNSPECIFIED,Strength.PREFERRED,Strength.MANDATORY
TRAIN = (
    ('我想{a}在{x}。',U,None),('最好{a}在{x}。',P,None),('{a}必须在{x}。',M,None),
    ('{a}应尽量在{x}。',P,None),('{a}硬性规定为{x}。',M,None),
    ('就把{a}按{x}来找。',U,None),
    ('{a}必须在{x}，{b}尽量在{y}。',M,P),
    ('{a}尽量在{x}，{b}必须在{y}。',P,M),
    ('{a}在{x}，但{b}一定要在{y}。',U,M),
    ('{a}优先选{x}。{b}在{y}。',P,U),
    ('{a}必须在{x}。{b}在{y}就好。',M,U),
    ('{a}在{x}。{b}最好在{y}。',U,P),
    ('先把{a}的限制当硬性条件。',M,None),('原来关于{a}的要求放宽成偏好。',P,None),
)
CALIBRATION = (
    ('{a}以{x}为目标，尽量。',P,None),('{a}卡在{x}这个硬性范围。',M,None),
    ('{a}看{x}，{b}必须是{y}。',U,M),('{a}最好是{x}，{b}一定得在{y}。',P,M),
    ('把{a}从原来的愿望改为必须。',M,None),('把{a}改为最好满足的要求。',P,None),
)
HELD = (
    ('{a}能做到{x}会更好，{b}达不到{y}就不考虑。',P,M),
    ('{a}达不到{x}就不考虑，{b}能做到{y}会更好。',M,P),
    ('{a}按{x}找吧。{b}如果能在{y}就更好了。',U,P),
    ('{a}按{x}找吧。对{b}，{y}是不能让步的。',U,M),
    ('{a}必须是{x}。但我说的必须只针对{a}，{b}达到{y}算额外的好处。',M,P),
    ('不强求{a}在{x}，但{b}不到{y}这一次就不行。',P,M),
    ('{a}是加分项，不用达到{x}也行。',P,None),
    ('把原来{a}的线收紧，这一项没过就别选。',M,None),
    ('{a}维持原先的口径，{b}达到{y}是不可商量的。',U,M),
    ('{a}只是优先考虑，{b}按{y}看看有哪些。',P,U),
)
FIELDS = {
    'train': (
        ('评分','4.5分以上','价格','200元以内'),('价格','300元上下','评分','4分以上'),
        ('步行时长','10分钟内','参观时长','2小时'),('房间数量','2间','入住时间','晚上八点前'),
        ('总价','900元以内','单人费用','100元以内'),('可用座位','五个以上','音量','50分贝以下'),
    ),
    'val': (('评分','4分以上','押金','200元以内'),('归还时间','周五前','等候时间','15分钟以内')),
    'contrast': (
        ('评分','4.5分以上','总预算','350元以内'),('总预算','300元以内','评分','4分以上'),
        ('通勤时间','半小时以内','厅内席位','八个以上'),('用水量','3升以内','完成时长','20分钟内'),
        ('看护人数','三位','接送时间','七点以前'),('睡眠时长','7小时','起床时间','六点以后'),
    ),
}
# These source turns were reviewed only for strength of the rating requirement.
NATURAL = {
    'train': (
        ('11900',0,P),('11900',8,P),('5592',6,P),('7817',4,P),('8622',0,P),
        ('11206',0,P),('9620',2,P),('11770',8,P),('12031',4,U),('8283',0,U),
        ('10232',0,U),('10232',4,U),('10752',6,U),('8939',6,U),
    ),
    'val': (
        ('7684',0,P),('8747',0,P),('8747',10,U),('12461',24,U),('9182',0,P),
        ('9182',4,P),('11075',2,U),('11952',4,P),('11479',10,U),('10690',10,U),
    ),
    'test': (
        ('12479',8,P),('10838',2,U),('3009',16,P),('9241',4,U),('7524',4,U),
        ('7524',8,U),('8530',8,U),('12332',8,U),('10074',0,U),('11023',4,P),
        ('8226',0,P),('9085',0,P),('9085',10,P),('9219',0,P),('9219',10,P),
        ('11628',6,M),
    ),
}
# Only explicit clauses qualify as a rule-based strength label. An unresolved
# sentence can be sent to the language reader rather than changing policy silently.
PREFERRED = re.compile(r'最好|尽量|优先|更好|加分项|不强求|放宽成偏好')
MANDATORY = re.compile(r'必须|硬性|一定(?:要|得)|不可商量|不能让步|就不考虑|就不行|没过就别选')
NEGATED_FORCE = re.compile(
    r'不一定(?:要|得)|(?:不是|并非|不属于).{0,4}(?:必须|硬性)|'
    r'(?:不(?:用|需|能)|别|不要).{0,5}(?:当作|当成|视为|作为).{0,5}(?:必须|硬性)|'
    r'(?:没|没有)说.{0,4}(?:必须|硬性)'
)
MIXED_SCOPE = re.compile(r'并非都|不全是|不是都')
PARTS = re.compile(r'[，。；、,;!?！？\n]')


def lexical(text, field):
    sections=[clause for clause in PARTS.split(text) if field in clause]
    strength=set()
    for clause in sections:
        if MIXED_SCOPE.search(clause):
            return U
        relaxed=bool(NEGATED_FORCE.search(clause))
        optional=bool(PREFERRED.search(clause)) or relaxed
        mandatory=bool(MANDATORY.search(clause)) and not relaxed
        if optional and mandatory:
            return U
        if optional or mandatory:
            strength.add(P if optional else M)
    return strength.pop() if len(strength)==1 else U


def texts(directory):
    archives={part:directory/f'{part}.json.zip' for part in ARCHIVE_HASHES}
    rows=[]
    for part,path in archives.items():
        if sha(path)!=ARCHIVE_HASHES[part]:
            raise ValueError('Unexpected CrossWOZ revision')
        with ZipFile(path) as corpus:
            data=json.loads(corpus.read(f'{part}.json'))
        for dialogue,turn,label in NATURAL[part]:
            message=data[dialogue]['messages'][turn]
            if message['role']!='usr' or '评分' not in message['content']:
                raise ValueError('Gold requirement reference no longer identifies a user rating request')
            rows.append(dict(split=part,kind='original',text=message['content'],field='评分',label=int(label),
                             reference=f'{part}/{dialogue}/{turn}'))
    for part,groups in FIELDS.items():
        frames={'train':TRAIN,'val':CALIBRATION,'contrast':HELD}[part]
        for group,(a,x,b,y) in enumerate(groups):
            for scenario,(pattern,one,two) in enumerate(frames):
                content=pattern.format(a=a,x=x,b=b,y=y)
                for side,(field,label) in enumerate(((a,one),(b,two))):
                    if label is not None:
                        rows.append(dict(split=part,kind='controlled',text=content,field=field,label=int(label),
                                         reference=f'{part}/controlled/{group}/{scenario}/{side}'))
    return rows,archives


REVISION_TURNS=(
    ('评分这项能在{score}分以上就更好，差一点也可以。',P),
    ('评分从现在起是必须过的线。',M),
    ('总预算必须在350元以内，评分维持先前的约定。',U),
    ('评分只算加分项，达不到也可以。',P),
    ('评分这一项是不可商量的条件。',M),
)


def original_offers(source, archive):
    if sha(archive)!=ARCHIVE_HASHES['test']:
        raise ValueError('Offer data mismatch')
    with ZipFile(archive) as file:
        records=json.loads(file.read('test.json'))
    saved=json.loads(source.read_text(encoding='utf-8'))
    output=[]
    extra=[]
    for group in saved['source_cases']:
        dialogue=group['dialogue']
        observations=group['observations']
        slots=[record['name'] for record in observations]
        verified=[]
        for record in observations:
            evidence=records[dialogue]['messages'][record['turn']]
            if evidence['role']!='sys' or evidence['content']!=record['evidence']:
                raise ValueError('An offer no longer matches the corpus')
            interval=candidate_score(evidence['content'],record['name'],slots)
            if interval!=NumericInterval(record['score'],record['score']):
                raise ValueError('No exact current rating for an audit offer')
            verified.append((record['turn'],interval.lower))
        above,=tuple(i for i,(_,score) in enumerate(verified) if score>=group['threshold'])
        turn=max(tick for tick,_ in verified)
        scenario=dict(dialogue=dialogue, threshold=group['threshold'], offers=slots,
                      observations=verified, above=above)
        references=[]
        for offset,(pattern,label) in enumerate(REVISION_TURNS,1):
            text=pattern.format(score=f"{group['threshold']/1000:.3f}".rstrip('0').rstrip('.'))
            if offset==1:
                parsed=requirement(text)
                if parsed is None or parsed[:2]!=(group['threshold'],True):
                    raise ValueError('First preference turn did not declare the investigated threshold')
            ref=f'trajectory/{dialogue}/{offset}'
            extra.append(dict(split='trajectory',kind='controlled',text=text,field='评分',
                              label=int(label),reference=ref,tick=turn+offset))
            references.append(ref)
        output.append(dict(scenario,references=references))
    return output,extra


class StrengthHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.model=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,40),nn.GELU(),nn.Linear(40,3))

    def forward(self,x):
        return self.model(x)


def fit(features,target,indices,seed,path):
    torch.manual_seed(seed)
    random=torch.Generator().manual_seed(seed)
    head=StrengthHead(features.shape[-1])
    optimizer=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.04)
    indices=torch.tensor(indices)
    labels=[indices[target[indices]==label] for label in range(3)]
    for _ in range(180):
        batch=torch.cat([index[torch.randint(len(index),(8,),generator=random)] for index in labels])
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(head(features[batch]),target[batch])
        loss.backward()
        optimizer.step()
    atomic_save(head.state_dict(),path)
    reloaded=StrengthHead(features.shape[-1])
    reloaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        result=reloaded(features)
        if not torch.equal(result,head(features)):
            raise ValueError('Strength changed when reloaded')
    return result.softmax(dim=-1)


def calibrate(rows,probs):
    chosen=[(row,prob) for row,prob in zip(rows,probs,strict=True) if row['split']=='val']
    values=sorted({float(prob.max()) for _,prob in chosen})
    options=[0.,*((a+b)/2 for a,b in zip(values,values[1:])),1.]
    def evaluate(cutoff):
        wrong_update=correct=0
        for row,scores in chosen:
            pred=int(scores.argmax()) if float(scores.max())>cutoff else int(U)
            wrong_update+=int(pred!=U and pred!=row['label'])
            correct+=int(pred==row['label'])
        return -wrong_update,correct,-cutoff
    return max(options,key=evaluate)


def predictions(rows,probs,threshold):
    confidence,best=probs.max(dim=-1)
    return {row['reference']:int(pred) if float(margin)>threshold else int(U)
            for row,pred,margin in zip(rows,best,confidence,strict=True)}


def evaluate(rows,verdicts):
    summary={}; details=[]; pairs={}
    for row in rows:
        split=row['split']
        if split=='train':
            continue
        wanted=row['label']
        predicted=verdicts[row['reference']]
        stats=summary.setdefault(split,Counter(rows=0,correct=0,soft=0,hard=0,unscoped=0,
                                              hard_as_soft=0,soft_as_hard=0,spurious_strength=0))
        stats.update(rows=1,correct=int(wanted==predicted),soft=int(wanted==P),hard=int(wanted==M),
                     unscoped=int(wanted==U),hard_as_soft=int(wanted==M and predicted==P),
                     soft_as_hard=int(wanted==P and predicted==M),spurious_strength=int(wanted==U and predicted!=U))
        if split=='contrast':
            pairs.setdefault(row['reference'].rsplit('/',1)[0],[]).append(wanted==predicted)
        details.append(dict(**row,predicted=predicted))
    return dict(summary=summary,details=details,paired=sum(len(group)==2 and all(group) for group in pairs.values()),
                paired_total=sum(len(group)==2 for group in pairs.values()))


def trajectory(scores,scenarios,rows,path=None):
    valid=0
    summary=Counter(total_turns=0,correct_turns=0,complete_dialogues=0,incorrectly_eligible=0,
                    stale_evidence_checks=0)
    details=[]
    index={row['reference']:row for row in rows}
    for scenario in scenarios:
        state=NumericPreferenceState(2,2)
        lower=1-scenario['above']
        for candidate,(tick,score) in enumerate(scenario['observations']):
            state.observations.record(candidate,0,NumericInterval(score,score),tick)
        # An unrelated price minimum is held constant across all rating revisions.
        state.revise(1,0,threshold=1,strength=M)
        stages=[]
        for step,ref in enumerate(scenario['references']):
            row=index[ref]
            predicted=Strength(scores[ref])
            if step==0:
                state.revise(0,row['tick'],threshold=scenario['threshold'],strength=predicted)
            elif predicted!=U:
                state.revise(0,row['tick'],strength=predicted)
            low,high=state.assess_candidate(lower,0), state.assess_candidate(1-lower,0)
            if step in (1,2,4):
                expected=Verdict.BLOCKED
            else:
                expected=Verdict.PREFERENCE_MISSED
            correct=low==expected and high==Verdict.SATISFIED
            if expected==Verdict.BLOCKED and low==Verdict.PREFERENCE_MISSED:
                summary['incorrectly_eligible']+=1
            stages.append(dict(reference=ref,expected=int(expected),low=int(low),high=int(high),correct=correct))
        latest=index[scenario['references'][-1]]['tick']
        assert not state.revise(0,latest-5,threshold=100,strength=P)
        state.observations.unverified(1-lower,0,latest+1)
        pending=state.assess_candidate(1-lower,0)
        separate=state.assess_candidate(1-lower,1)
        evidence_ok=(pending==Verdict.NEEDS_EVIDENCE and separate==Verdict.NEEDS_EVIDENCE)
        summary.update(total_turns=len(stages),correct_turns=sum(stage['correct'] for stage in stages),
                       complete_dialogues=int(all(stage['correct'] for stage in stages) and evidence_ok),
                       stale_evidence_checks=int(evidence_ok))
        details.append(dict(dialogue=scenario['dialogue'],stages=stages,after_recheck=int(pending)))
        if path and valid==0:
            atomic_save(state.state_dict(),path)
            restored=NumericPreferenceState(2,2)
            restored.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            if not all(torch.equal(a,b) for a,b in zip(state.buffers(),restored.buffers(),strict=True)):
                raise ValueError('A saved preference or observation changed')
            assert restored.assess_candidate(1-lower,0)==pending
            restored.clear(0,latest+2)
            assert restored.assess_candidate(lower,0)==Verdict.UNCONSTRAINED
            assert restored.assess_candidate(1-lower,1)==separate
            valid+=1
    return dict(summary=summary,details=details)


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started=perf_counter()
    torch.set_num_threads(2)
    rows,archives=texts(args.crosswoz)
    historic=args.previous/'result.json'
    offer_source=args.previous/'scoped-comparator-replay.json'
    prior=json.loads(historic.read_text(encoding='utf-8'))
    scenarios,extras=original_offers(offer_source,archives['test'])
    rows+=extras
    weights=(args.checkpoint,*(MODEL/name for name in FILES),
             *(folder/name for folder in args.layers for name in ('attention.pt','comparison.json')))
    paths=(*weights,*archives.values(),historic,offer_source,Path(__file__),
           Path(__file__).parents[1]/'spora/research_numeric_preference.py',
           Path(__file__).parents[1]/'spora/research_numeric_conditions.py')
    digests={path:sha(path) for path in paths}
    known={Path(path).resolve():digest for path,digest in prior['sources'].items()}
    if any(known.get(path.resolve())!=digests[path] for path in weights):
        raise ValueError('Expected the established two recurrent replacements')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=load_full_streamed(stage_output_projection=True)
    runtime=load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    identity=frozen_digest(runtime.organism,runtime.state)
    if identity!=prior['individual_sha256']:
        raise ValueError('Unexpected individual')
    layers=load_recurrent_replacements(runtime.decoder.eval().requires_grad_(False),args.layers,digests[args.checkpoint])
    if tuple(layers)!=(19,22):
        raise ValueError('Unexpected recurrent layout')
    with using(layers,'recurrent'):
        raw,scoped=encode(model,tokenizer,rows)
    args.output.mkdir(parents=True)
    saved=[]
    labels=torch.tensor([row['label'] for row in rows])
    train=[i for i,row in enumerate(rows) if row['split']=='train']
    modes={'lexical':{row['reference']:int(lexical(row['text'],row['field'])) for row in rows}}
    thresholds={}
    for name,features in (('raw',raw),('scoped',scoped)):
        files=[args.output/f'{name}-{seed}.pt' for seed in SEEDS]
        saved+=files
        ensemble=torch.stack([fit(features,labels,train,seed,path) for seed,path in zip(SEEDS,files,strict=True)]).mean(0)
        thresholds[name]=calibrate(rows,ensemble)
        modes[name]=predictions(rows,ensemble,0.)
        modes[name+'_guarded']=predictions(rows,ensemble,thresholds[name])
    report={mode:evaluate(rows,results) for mode,results in modes.items()}
    traces={mode:trajectory(results,scenarios,rows) for mode,results in modes.items()}
    snapshot=args.output/'preference-state.pt'
    traces['source_labels']=trajectory({row['reference']:row['label'] for row in rows},
                                      scenarios,rows,snapshot)
    if identity!=frozen_digest(runtime.organism,runtime.state) or any(sha(path)!=value for path,value in digests.items()):
        raise ValueError('Audited input or original individual changed')
    store_json(args.output/'result.json',
               dict(report=report,trajectories=traces,thresholds=thresholds,
                    rows=Counter(row['split'] for row in rows),sources={str(p):v for p,v in digests.items()},
                    heads={p.name:sha(p) for p in (*saved,snapshot)},individual_sha256=identity,
                    seconds=perf_counter()-started))
    for mode,result in report.items():
        print(mode,result['summary'],result['paired'],result['paired_total'],traces[mode]['summary'],flush=True)
    print('source labels',traces['source_labels']['summary'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','crosswoz','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
