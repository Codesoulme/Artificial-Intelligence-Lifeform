"""Evaluate local concessions and general rating revisions with candidate-scoped state."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F

from scripts.audit_spora_action_candidate_binding import (
    ARCHIVE_HASHES, FILES, MODEL, SEEDS, AutoTokenizer, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.audit_spora_evidence_qualification import encode
from scripts.audit_spora_numeric_preference import StrengthHead, original_offers
from scripts.audit_spora_numeric_conditions import units
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_numeric_conditions import NumericInterval
from spora.research_numeric_exceptions import NumericExceptionState, ScopeUpdate
from spora.research_numeric_preference import CandidateVerdict as Verdict, RequirementStrength as Strength


N,L,G=ScopeUpdate.UNRESOLVED,ScopeUpdate.CANDIDATE_ONLY,ScopeUpdate.ALL_CANDIDATES
TRAIN=(
    ('评分只给{a}一个例外，其他仍按原规定。',L,N),
    ('评分这一项，只接受{b}低一点。',N,L),
    ('从现在起，所有候选评分都可以低一点。',G,G),
    ('每个候选的评分统一放宽，后续都按偏好。',G,G),
    ('预算允许{a}超一点，评分要求没变。',N,N),
    ('{a}的位置挺好的，评分尚未确认。',N,N),
    ('评分低一点或许也行，我还没决定。',N,N),
    ('{b}的评分可以例外，其他照旧；预算要求不用改。',N,L),
    ('以后评分都不再是硬性条件，{a}和{b}也按新的来。',G,G),
    ('评分这家差一点也行，就这个。',L,N),
)
VAL=(
    ('这回只通融{a}，它的评分低一点没关系。',L,N),
    ('以后无论哪个候选，评分和原来差一点都可以。',G,G),
    ('评分规则照旧，{a}的价格可以稍高。',N,N),
    ('我还没决定是否放宽评分。',N,N),
    ('这家就当作评分特例，要是别的还按原要求。',L,N),
)
HELD=(
    ('让{a}在评分上破一次例，其他照先前。',L,N),
    ('评分这一项，{b}就这一次可以少一点。',N,L),
    ('接下来无论看哪一家，评分只是参考。',G,G),
    ('评分对每一家都不用卡死，后面也一样。',G,G),
    ('{a}的预算可以特殊一点。评分要求照旧。',N,N),
    ('我只是问能否放宽评分，先别改。',N,N),
    ('要是这家评分差得不多我再考虑，现在不定。',N,N),
    ('我可以接受这家评分略低，别的仍卡原线。',L,N),
    ('{a}的评分可以差点，{b}仍需满足原要求。',L,N),
    ('评分还是原线。至于{b}的入住时间，可以让一步。',N,N),
    ('就{b}这一家，分数不够我也认。',N,L),
    ('从今往后大家都按评分只是建议来处理。',G,G),
)
NAMES={
    'train': (('雾桥馆','茉莉馆'),('梧桐旅舍','山风旅舍'),('明镜茶坊','听雨茶坊'),
              ('暖沙客店','春树客店'),('花钟剧场','白页剧场'),('木蒿饭店','北星饭店')),
    'val': (('微光馆','燕语馆'),('青丝楼','秀石楼')),
    'test': (('春申旅馆','晚溪客舍'),('桐油饭庄','野草餐厅'),('松露剧场','赤羽厅'),
             ('红门场馆','青沙场馆'),('缀光露营地','白羊营地'),('清鹿博物馆','薄云博物馆')),
}
RATING = re.compile(r'评分|分数')
RELAX = re.compile(r'放宽|通融|例外|特例|破.{0,2}例|低.{0,4}(?:可以|没关系|也行)|略低|少一点|不用卡死|只是参考|仅作参考|只是建议|不再是硬性|不够我也认|差点')
GLOBAL = re.compile(r'所有|每一家|每个|以后|今后|从今往后|无论|哪一家')
UNCERTAIN = re.compile(r'还没决定|或许|是否|先别改|如果|要是.{0,10}再考虑|现在不定')
KEEP = re.compile(r'其他|别的|照旧|照先前|原要求|不变|这一次|这回|只给|只接受|就这一次')
FOCUS = re.compile(r'这家|这一家|它的评分')


RATING_TOPIC = re.compile(r'^(?:关于|说到|至于)?(?:评分|分数)(?:这一项|这项|这一条|这方面|的要求)?$')
OTHER_FIELD = re.compile(r'预算|价格|时长|入住时间|交通|金额|座位|车程')
UNIVERSAL_TOPIC = re.compile(r'无论.{0,10}(?:哪一家|哪家|哪个候选)|(?:每一家|所有候选)')
FOCUSED_FOLLOWUP = re.compile(r'把它的(?:地址|电话)|就选这家|就这个')
NEGATED_RELAX = re.compile(r'(?:没有|没|并未|不允许|不要|不能).{0,6}(?:放宽|例外|特例|破例)')
SENTENCES = re.compile(r'[。！？!?；;]')
SECTIONS = re.compile(r'[，,]')


def lexical(row):
    text=row['text']
    if UNCERTAIN.search(text):
        return N
    signaled=set()
    for sentence in SENTENCES.split(text):
        clauses=[part.strip() for part in SECTIONS.split(sentence) if part.strip()]
        for index,phrase in enumerate(clauses):
            previous=clauses[index-1] if index else ''
            anchored=RATING.search(phrase) or (RATING_TOPIC.fullmatch(previous)
                       and not OTHER_FIELD.search(phrase))
            if not anchored or not RELAX.search(phrase) or NEGATED_RELAX.search(phrase):
                continue
            universal=GLOBAL.search(phrase) or UNIVERSAL_TOPIC.search(previous)
            if universal and not KEEP.search(phrase):
                signaled.add(G)
            elif row['candidate'] in phrase or (row['candidate']==row['focus'] and
                    (FOCUS.search(phrase) or FOCUSED_FOLLOWUP.search(text) and not GLOBAL.search(text))):
                signaled.add(L)
    return signaled.pop() if len(signaled)==1 else N

def sentence_rows():
    rows=[]
    for split,groups in NAMES.items():
        frames={'train':TRAIN,'val':VAL,'test':HELD}[split]
        for case,(a,b) in enumerate(groups):
            for index,(text,left,right) in enumerate(frames):
                for side,(candidate,label) in enumerate(((a,left),(b,right))):
                    rows.append(make_row(split,f'{split}/{case}/{index}/{side}',text.format(a=a,b=b),
                                         candidate,a,label))
    return rows


def make_row(split,reference,text,candidate,focus,label):
    return dict(split=split,reference=reference,text=text,
                field=f'评分，候选人或地点是{candidate}，正在讨论{focus}',candidate=candidate,
                focus=focus,label=int(label))


def authentic_case(archive):
    if sha(archive)!=ARCHIVE_HASHES['test']:
        raise ValueError('Original example archive changed')
    with ZipFile(archive) as z:
        docs=json.loads(z.read('test.json'))
    turns=docs['10001']['messages'][:3]
    question,offer,reply=[turn['content'] for turn in turns]
    title='比格比萨(新华店)'
    found=re.search(r'评分只有(\d+(?:\.\d+)?)分',offer)
    if (tuple(turn['role'] for turn in turns)!=('usr','sys','usr') or title not in offer or not found
            or '最好餐馆的评分是5分' not in question or '评分差点无所谓' not in reply or '它的地址' not in reply):
        raise ValueError('Review no longer identifies the local exception example')
    names=(title,'另一家餐馆')
    result=[make_row('original',f'original/10001/{i}',reply,name,title,(L,N)[i])
            for i,name in enumerate(names)]
    return result,dict(data='test/10001',utterances=[question,offer,reply],score=units(found[1]),threshold=5000)


def trajectories(offers):
    frames=(HELD[0],HELD[4],HELD[2],HELD[1])
    rows=[];cases=[]
    for offer in offers:
        a,b=offer['offers']
        reference=f"trajectory/{offer['dialogue']}"
        case=dict(reference=reference,observations=offer['observations'],
                  threshold=max(score for _,score in offer['observations'])+50)
        if case['threshold']>5000:
            raise ValueError('Benchmark requires two reported scores below the simulated minimum')
        for step,(template,left,right) in enumerate(frames):
            text=template.format(a=a,b=b)
            for i,(candidate,label) in enumerate(((a,left),(b,right))):
                rows.append(make_row('trajectory',f'{reference}/{step}/{i}',text,candidate,a,label))
        cases.append(case)
    return rows,cases


def fit(x,y,train,seed,path):
    torch.manual_seed(seed)
    random=torch.Generator().manual_seed(seed)
    head=StrengthHead(x.shape[-1])
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.04)
    train=torch.tensor(train)
    groups=[train[y[train]==label] for label in range(3)]
    for _ in range(180):
        batch=torch.cat([group[torch.randint(len(group),(8,),generator=random)] for group in groups])
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(head(x[batch]),y[batch])
        loss.backward()
        opt.step()
    atomic_save(head.state_dict(),path)
    loaded=StrengthHead(x.shape[-1])
    loaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        logits=loaded(x)
        if not torch.equal(logits,head(x)):
            raise ValueError('Trained readout changed after reload')
    return logits.softmax(-1)


def decode(rows,probs,cutoff):
    values,classes=probs.max(-1)
    return {row['reference']:int(label) if float(value)>cutoff else int(N)
            for row,label,value in zip(rows,classes,values,strict=True)}


def calibrate(rows,probs):
    examples=[i for i,row in enumerate(rows) if row['split']=='val']
    chosen=[rows[i] for i in examples]
    values=sorted({float(probs[i].max()) for i in examples})
    options=[0.,*((a+b)/2 for a,b in zip(values,values[1:])),1.]
    def grade(cutoff):
        predictions=decode(chosen,probs[examples],cutoff)
        wrong=sum(predictions[row['reference']] not in (N,row['label']) for row in chosen)
        right=sum(predictions[row['reference']]==row['label'] for row in chosen)
        return -wrong,right,-cutoff
    return max(options,key=grade)


def metrics(rows,predictions):
    summary={}; examples={}; details=[]
    for row in rows:
        if row['split']=='train':
            continue
        split=row['split']
        pred=predictions[row['reference']]
        wanted=row['label']
        bucket=summary.setdefault(split,Counter(rows=0,correct=0,local_as_global=0,spurious_change=0))
        bucket.update(rows=1,correct=int(pred==wanted),local_as_global=int(wanted==L and pred==G),
                      spurious_change=int(wanted==N and pred!=N))
        examples.setdefault((split,row['reference'].rsplit('/',1)[0]),[]).append(pred==wanted)
        details.append(dict(**row,predicted=pred))
    for (split,_),flags in examples.items():
        assert len(flags)==2
        summary[split].update(pairs=1,both=int(all(flags)))
    return dict(summary=summary,details=details)


def scope_action(state,predictions,tick):
    if predictions==(G,G):
        state.revise(0,tick,strength=Strength.PREFERRED)
    elif predictions in ((L,N),(N,L)):
        target=0 if predictions==(L,N) else 1
        state.authorize(target,0,tick,rule_revision=int(state.revised_at[0]),
                        evidence_revision=int(state.observations.evidence.checked_at[target,0]))


def replay(cases,decisions,snapshot=None):
    summary=Counter(trajectories=0,complete=0,stages=0,correct=0,spillover=0)
    out=[]
    for case_index,case in enumerate(cases):
        state=NumericExceptionState(2,2)
        for i,(tick,score) in enumerate(case['observations']):
            state.observations.record(i,0,NumericInterval(score,score),tick)
            state.observations.record(i,1,NumericInterval(50,50),tick)
        base=max(tick for tick,_ in case['observations'])+1
        state.revise(0,base,threshold=case['threshold'],strength=Strength.MANDATORY)
        state.revise(1,base,threshold=100,strength=Strength.MANDATORY)
        trace=[]
        for step,bound in enumerate(((True,False),(True,False),(False,False),(False,True))):
            tick=base+2*step+1
            if step==3:
                state.revise(0,tick-1,strength=Strength.MANDATORY)
            wanted=(Strength.PREFERRED if step==2 else Strength.MANDATORY)
            refs=tuple(f"{case['reference']}/{step}/{i}" for i in range(2))
            scope_action(state,tuple(ScopeUpdate(decisions[ref]) for ref in refs),tick)
            granted=tuple(state.has_exception(i,0) for i in range(2))
            level=Strength(int(state.strength[0]))
            intact=all(state.assess_candidate(i,1)==Verdict.BLOCKED for i in range(2))
            hit=granted==bound and level==wanted and intact
            spill=any(allowed and not expected for allowed,expected in zip(granted,bound,strict=True))
            summary.update(stages=1,correct=int(hit),
                           spillover=int(spill or level==Strength.PREFERRED and wanted==Strength.MANDATORY))
            trace.append(dict(correct=hit,granted=granted,expected=bound,strength=int(level),
                              expected_strength=int(wanted),other_condition_intact=intact))
        summary.update(trajectories=1,complete=int(all(item['correct'] for item in trace)))
        if snapshot and case_index==0:
            atomic_save(state.state_dict(),snapshot)
            loaded=NumericExceptionState(2,2)
            loaded.load_state_dict(torch.load(snapshot,map_location='cpu',weights_only=True))
            assert loaded.has_exception(1,0) and not loaded.has_exception(0,0)
            assert not loaded.has_exception(1,1)
            shown_tick=int(loaded.observations.evidence.checked_at[1,0])
            shown_rule=int(loaded.revised_at[0])
            loaded.observations.unverified(1,0,tick+1)
            assert not loaded.has_exception(1,0)
            assert not loaded.authorize(1,0,tick+2,rule_revision=shown_rule,evidence_revision=shown_tick)
        out.append(dict(reference=case['reference'],stages=trace))
    return dict(summary=summary,details=out)


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    start=perf_counter()
    torch.set_num_threads(2)
    archives={name:args.crosswoz/f'{name}.json.zip' for name in ARCHIVE_HASHES}
    rating_data=args.numeric/'scoped-comparator-replay.json'
    authentic,review=authentic_case(archives['test'])
    offers,_=original_offers(rating_data,archives['test'])
    additions,cases=trajectories(offers)
    rows=sentence_rows()+authentic+additions
    reference=args.previous/'result.json'
    prior=json.loads(reference.read_text(encoding='utf-8'))
    weights=(args.checkpoint,*(MODEL/name for name in FILES),
             *(layer/name for layer in args.layers for name in ('attention.pt','comparison.json')))
    fields=(*weights,reference,rating_data,archives['test'],Path(__file__),
            Path(__file__).parents[1]/'spora/research_numeric_exceptions.py',
            Path(__file__).parents[1]/'spora/research_numeric_preference.py')
    digests={path:sha(path) for path in fields}
    known={Path(path).resolve():digest for path,digest in prior['sources'].items()}
    if any(known.get(path.resolve())!=digests[path] for path in weights):
        raise ValueError('Backbone differs from the documented preference experiment')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=load_full_streamed(stage_output_projection=True)
    runtime=load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    identity=frozen_digest(runtime.organism,runtime.state)
    if identity!=prior['individual_sha256']:
        raise ValueError('Original individual changed')
    layers=load_recurrent_replacements(runtime.decoder.eval().requires_grad_(False),args.layers,digests[args.checkpoint])
    if tuple(layers)!=(19,22):
        raise ValueError('Expected the previously selected recurrent layers')
    with using(layers,'recurrent'):
        unscoped,scoped=encode(model,tokenizer,rows)
    args.output.mkdir(parents=True)
    targets=torch.tensor([row['label'] for row in rows])
    train=[i for i,row in enumerate(rows) if row['split']=='train']
    modes={'lexical':{row['reference']:int(lexical(row)) for row in rows}}
    files={}; thresholds={}
    for tag,feature in (('raw',unscoped),('scoped',scoped)):
        heads=[args.output/f'{tag}-{seed}.pt' for seed in SEEDS]
        probabilities=torch.stack([fit(feature,targets,train,seed,path)
                                   for seed,path in zip(SEEDS,heads,strict=True)]).mean(0)
        thresholds[tag]=calibrate(rows,probabilities)
        modes[tag]=decode(rows,probabilities,0.)
        modes[tag+'_guarded']=decode(rows,probabilities,thresholds[tag])
        files.update({path.name:sha(path) for path in heads})
    results={mode:metrics(rows,pred) for mode,pred in modes.items()}
    traces={mode:replay(cases,pred) for mode,pred in modes.items()}
    path=args.output/'exception-state.pt'
    correct={row['reference']:row['label'] for row in rows}
    traces['source_labels']=replay(cases,correct,path)
    original_trace={}
    for mode,decisions in dict(**modes,source_labels=correct).items():
        state=NumericExceptionState(2,1)
        state.observations.record(0,0,NumericInterval(review['score'],review['score']),1)
        state.revise(0,2,threshold=review['threshold'],strength=Strength.PREFERRED)
        chosen=tuple(ScopeUpdate(decisions[row['reference']]) for row in authentic)
        scope_action(state,chosen,3)
        original_trace[mode]=dict(exception=state.has_exception(0,0),other=state.has_exception(1,0),
                                  global_revision=int(state.revised_at[0])!=2)
    assert traces['source_labels']['summary']['complete']==len(cases)
    files[path.name]=sha(path)
    if identity!=frozen_digest(runtime.organism,runtime.state) or any(sha(path)!=digest for path,digest in digests.items()):
        raise ValueError('Audited input or original individual changed')
    store_json(args.output/'result.json',
               dict(results=results,trajectories=traces,native=dict(**review,trace=original_trace),thresholds=thresholds,heads=files,
                    rows=Counter(row['split'] for row in rows),individual_sha256=identity,
                    sources={str(path):h for path,h in digests.items()},seconds=perf_counter()-start))
    for name,result in results.items():
        print(name,result['summary'],traces[name]['summary'],flush=True)
    print('source labels',traces['source_labels']['summary'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','crosswoz','previous','numeric','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
