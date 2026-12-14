"""Train evidence qualification and replay the associated state updates."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F

from scripts.audit_spora_condition_evidence import (
    FILES, KEYS, MODEL, SEEDS, AutoTokenizer, capture, evidence_rows, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_condition_evidence import ConditionEvidenceReadout, ConditionStatus
from spora.research_evidence_qualification import Assessment, AssessedConditionState, EvidenceQualificationHead


U,D,V=Assessment.UNVERIFIED,Assessment.DENIED,Assessment.VERIFIED
LOOKUP = {
    '评分': ('评分','评价分数'), '价格': ('价格','价钱','房价'), '门票': ('门票','票价'),
    '游玩时间': ('游玩时间','游玩时长'), '周边景点': ('周边景点','附近景点','周围景点'),
}
MISSING = re.compile(r'没(?:有)?查到|查不(?:到|出)|未查到|没有.{0,7}信息|暂无.{0,7}信息|'
                     r'暂时没有|尚未确认|不太清楚|不清楚|没找到|没有找到|没有评分')
QUALIFIED_SEARCH = re.compile(r'符不符合|符合.{0,8}(?:要求|条件|的(?:酒店|景点|餐馆))|(?:要求|条件).{0,5}符合')
VALUE = re.compile(r'\d+(?:\.\d+)?|免费')

TRAIN = (
    ('目前查不到这里是否具备{a}',U),('报告里还未注明有没有{a}',U),
    ('已经核对，可以提供{a}',V),('已经核对，不能提供{a}',D),
    ('对{a}能否满足还不太清楚',U),('已经确定{a}不能满足',D),
    ('{a}可以满足，但是没有查到{b}的资料',V,U),
    ('{a}没有，{b}目前还不确定有没有',D,U),
    ('{a}没有查到结果，{b}明确不能提供',U,D),
    ('{a}能提供，{b}不能提供',V,D),
    ('如果可以提供{a}我再决定',U),('{a}后来核实是有的',V),
)
CALIBRATION = (
    ('没有说明能否给到{a}',U),('明确说不满足{a}',D),('该项已经确认支持{a}',V),
    ('{a}明确可用，{b}尚在查询',V,U),('{a}不具备，{b}经确认有',D,V),
)
HELD = (
    ('刚去确认过，能提供{a}',V),
    ('刚去确认过，{a}实际不对外开放',D),
    ('刚去打听过，仍说不准办不办得到{a}',U),
    ('{a}能不能办要等明天通知',U),
    ('原先以为没有，刚被告知{a}确实有',V),
    ('上次说有，现在答复{a}落空了',D),
    ('{a}这项一点也没问题，{b}还得问一声',V,U),
    ('对{a}能肯定不提供，{b}则没拿到说法',D,U),
    ('一时没查出{a}，不过已经证实{b}确实没有',U,D),
    ('{a}得先问清楚，可{b}可以确认能办',U,V),
    ('查询页面没注明{a}，所以还得问工作人员',U),
    ('已经回答不提供{a}，不用再查',D),
)
DOMAINS = {
    'train': (('叫醒服务','室内泳池'),('免费早餐','付费停车'),('健身房','暖气'),
              ('中式餐厅','宽带上网'),('接站服务','商务中心'),('洗衣服务','接待外宾')),
    'val': (('会议室','吹风机'),('国际长途服务','无烟房')),
    'contrast': (('雨天室内场地','五人座位'),('无线话筒','投影幕布'),('无障碍座位','伴奏文件'),
                 ('字幕选项','原声版本'),('轮椅通道','行李柜'),('宠物席位','晚间空位')),
}


def condition_items():
    output=[]
    for split,names in DOMAINS.items():
        forms={'train':TRAIN,'val':CALIBRATION,'contrast':HELD}[split]
        for domain,(a,b) in enumerate(names):
            for form,(template,*labels) in enumerate(forms):
                utterance=template.format(a=a,b=b)+'。'
                for side,(field,label) in enumerate(zip((a,b),labels)):
                    output.append(dict(split=split,text=utterance,field=field,label=int(label),
                                       reference=f'{split}/contrast/{domain}/{form}/{side}',kind='authored'))
    return output


def native_lookup(archives, taken):
    output=[]
    for part,path in archives.items():
        with ZipFile(path) as bundle:
            docs=json.loads(bundle.read(f'{part}.json'))
        selected={}
        for identifier,doc in docs.items():
            for index,turn in enumerate(doc['messages']):
                if turn['role']!='sys':
                    continue
                readings=[(field,value) for act,_,field,value in turn['dialog_act']
                          if act=='Inform' and field in LOOKUP]
                wanted={field:value for field,value in readings
                        if len({v for k,v in readings if k==field})==1}
                for clause in re.split(r'[，。！？；,!?;]',turn['content']):
                    text=clause.strip()
                    fields=[field for field,aliases in LOOKUP.items() if any(a in text for a in aliases)]
                    if len(fields)!=1 or fields[0] not in wanted or text in taken:
                        continue
                    field=fields[0]
                    value=wanted[field]
                    if value=='无' and MISSING.search(text) and not QUALIFIED_SEARCH.search(text):
                        label=U
                    elif value!='无' and field not in ('周边景点',) and VALUE.search(value) and VALUE.search(text) and not MISSING.search(text):
                        label=V
                    else:
                        continue
                    reference=f'{part}/{identifier}/{index}'
                    old=selected.get((text,field))
                    if old and old['label']!=label:
                        old['ambiguous']=True
                    elif not old:
                        selected[(text,field)]=dict(split=part,text=text,field=field,label=int(label),
                                                     reference=reference,kind='lookup')
        by_class={}
        for row in selected.values():
            if not row.get('ambiguous'):
                by_class.setdefault((row['field'],row['label']),[]).append(row)
        for key,rows in sorted(by_class.items()):
            count=(24 if part=='train' else 12)
            for row in sorted(rows,key=lambda item:sha256(item['reference'].encode()).digest())[:count]:
                if row['text'] not in taken:
                    output.append(row)
                    taken.add(row['text'])
    return output


def dataset(crosswoz):
    base,archives=evidence_rows(crosswoz)
    output=[dict(row,label=int(V if row['polarity'] else D),kind='facility') for row in base]
    taken={row['text'] for row in output}
    output+=native_lookup(archives,taken)
    output+=condition_items()
    if not all(any(row['split']==split and row['label']==U and row['kind']=='lookup' for row in output)
               for split in ('val','test')):
        raise ValueError('Natural uncertainty is absent from an evaluation partition')
    return output,archives


def encode(model, tokenizer, rows):
    delimiter='\n核对事项：'
    inputs=[dict(text=row['text']+delimiter+row['field']) for row in rows]
    states,_,offsets=capture(model,tokenizer,inputs)
    raw, scoped=[],[]
    for row,tokens,mapping in zip(rows,states,offsets,strict=True):
        source=[i for i,(left,right) in enumerate(mapping) if left<len(row['text']) and right>left]
        query=[i for i,(left,right) in enumerate(mapping) if right>len(row['text'])+len(delimiter) and right>left]
        if not source or not query:
            raise ValueError(f'Missing token span for {row["reference"]}')
        average=tokens[source].mean(0)
        raw.append(torch.cat((average,tokens[source[-1]])))
        scoped.append(torch.cat((average,tokens[query[-1]])))
    return torch.stack(raw),torch.stack(scoped)


def distribution(outputs, factored):
    if not factored:
        return outputs[0].softmax(dim=-1)
    known,yes=outputs[1].sigmoid(),outputs[2].sigmoid()
    return torch.stack((1-known,known*(1-yes),known*yes),dim=-1)


def fit(x,labels,indices,seed,path,*,factored):
    torch.manual_seed(seed)
    random=torch.Generator().manual_seed(seed)
    head=EvidenceQualificationHead(x.shape[-1])
    optimizer=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.04)
    indices=torch.tensor(indices)
    groups=[indices[labels[indices]==value] for value in range(3)]
    for _ in range(180):
        batch=torch.cat([group[torch.randint(len(group),(8,),generator=random)] for group in groups])
        categorical,attested,asserted=head(x[batch])
        y=labels[batch]
        known=y!=U
        if factored:
            loss=F.binary_cross_entropy_with_logits(attested,known.float())
            loss=loss+F.binary_cross_entropy_with_logits(asserted[known],(y[known]==V).float())
        else:
            loss=F.cross_entropy(categorical,y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    atomic_save(head.state_dict(),path)
    restored=EvidenceQualificationHead(x.shape[-1])
    restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        probs=distribution(restored(x),factored)
        if not torch.equal(probs,distribution(head(x),factored)):
            raise ValueError('Reload changed the evidence predictions')
    return probs


@torch.inference_mode()
def old_distribution(x, previous, record):
    found=[]
    for seed in SEEDS:
        path=previous/f'evidence-{seed}.pt'
        if sha(path)!=record['heads'][path.name]:
            raise ValueError('Unexpected v2 evidence weight')
        head=ConditionEvidenceReadout(x.shape[-1],len(KEYS))
        head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        found.append(head(x)[1])
    known=torch.stack(found).mean(0).softmax(dim=-1)
    return torch.cat((torch.zeros_like(known[:,:1]),known),dim=-1)


def decide(probs, cut):
    confidence,choices=probs.max(-1)
    return choices.masked_fill(confidence<=cut,U)


def calibration(rows, probabilities):
    selected=[i for i,item in enumerate(rows) if item['split']=='val']
    y=torch.tensor([rows[i]['label'] for i in selected])
    probs=probabilities[selected]
    values=sorted(set(probs.max(dim=-1).values.tolist()))
    cuts=[-1.,*((a+b)/2 for a,b in zip(values,values[1:])),1.]
    def grade(cutoff):
        yhat=decide(probs,cutoff)
        unsafe=((y==U)&(yhat!=U))|((y==D)&(yhat==V))
        return -int(unsafe.sum()),int((yhat==y).sum()),-cutoff
    return max(cuts,key=grade)


def replay(assessment):
    state=AssessedConditionState(2,2)
    state.assess(0,0,Assessment.VERIFIED,3)
    state.assess(1,0,Assessment.VERIFIED,3)
    state.assess(0,1,Assessment.DENIED,3)
    state.assess(0,0,assessment,7)
    if not state.permits(1,0) or state.permits(0,1):
        raise ValueError('An assessment crossed its address')
    return int(state.resolve(0,0)),int(state.current(0,0)),int(state.observed_at[0,0])


def measure(rows, predictions):
    views={}
    details=[]
    pair_states={}
    for row,pred in zip(rows,predictions.tolist(),strict=True):
        part=row['split']
        if part=='train':
            continue
        y=Assessment(row['label'])
        yhat=Assessment(pred)
        expected=replay(y)
        observed=replay(yhat)
        stats=views.setdefault(f'{part}/{row["kind"]}',Counter())
        stats.update(rows=1,exact=int(y==yhat),verified=int(y==V),denied=int(y==D),unknown=int(y==U),
                     unknown_correct=int(y==U and yhat==U),unknown_false_verify=int(y==U and yhat==V),
                     unknown_false_deny=int(y==U and yhat==D),denied_false_verify=int(y==D and yhat==V),
                     exact_state=int(expected==observed),
                     old_claim_lost_on_unknown=int(y==U and observed[0]!=int(ConditionStatus.VERIFIED)),
                     stale_claim_reused_as_current=int(y==U and observed[1]==int(ConditionStatus.VERIFIED)))
        details.append(dict(**row,prediction=pred,expected_state=expected,observed_state=observed))
        if row['kind']=='authored':
            key=row['reference'].rsplit('/',1)[0]
            pair_states.setdefault(key,[]).append(y==yhat)
    rollup={part:sum(len(flags)==2 and all(flags) for label,flags in pair_states.items()
                     if label.startswith(part+'/')) for part in ('val','contrast')}
    pair_total={part:sum(len(flags)==2 for label,flags in pair_states.items()
                         if label.startswith(part+'/')) for part in rollup}
    return dict(summary=views,paired=rollup,paired_total=pair_total,details=details)


def snapshot(path):
    state=AssessedConditionState(2,2)
    state.assess(0,0,V,3)
    state.assess(0,0,U,7)
    state.assess(1,0,V,4)
    atomic_save(state.state_dict(),path)
    restored=AssessedConditionState(2,2)
    restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    if not all(torch.equal(a,b) for a,b in zip(state.buffers(),restored.buffers(),strict=True)):
        raise ValueError('An assessment or fact was lost on reload')
    preserved=restored.resolve(0,0)==ConditionStatus.VERIFIED
    pending=restored.current(0,0)==ConditionStatus.UNKNOWN
    ignored=not restored.assess(0,0,V,6)
    restored.assess(0,0,Assessment.RETRACTED,8)
    retracted=restored.resolve(0,0)==ConditionStatus.UNKNOWN and int(restored.observed_at[0,0])==8
    other=restored.current(1,0)==ConditionStatus.VERIFIED
    if not all((preserved,pending,ignored,retracted,other)):
        raise ValueError('Temporal evidence transitions are wrong')
    return dict(preserved=preserved,pending=pending,ignored_late=ignored,retracted=retracted,other_address=other)


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    start=perf_counter()
    torch.set_num_threads(2)
    rows,archives=dataset(args.crosswoz)
    previous_file=args.previous/'result.json'
    prior=json.loads(previous_file.read_text(encoding='utf-8'))
    weights=(args.checkpoint,*(MODEL/name for name in FILES),
             *(root/name for root in args.layers for name in ('attention.pt','comparison.json')))
    paths=(*weights,*archives.values(),previous_file,Path(__file__),
           Path(__file__).parents[1]/'spora/research_evidence_qualification.py',
           Path(__file__).parents[1]/'spora/research_condition_evidence.py')
    digests={path:sha(path) for path in paths}
    known={Path(path).resolve():checksum for path,checksum in prior['sources'].items()}
    if any(known.get(path.resolve())!=digests[path] for path in weights):
        raise ValueError('Expected the v2 condition evidence backbone')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=load_full_streamed(stage_output_projection=True)
    runtime=load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    identity=frozen_digest(runtime.organism,runtime.state)
    if identity!=prior['individual_sha256']:
        raise ValueError('Unexpected individual')
    layers=load_recurrent_replacements(runtime.decoder.eval().requires_grad_(False),args.layers,digests[args.checkpoint])
    if tuple(layers)!=(19,22):
        raise ValueError('Expected the existing two recurrent replacements')
    with using(layers,'recurrent'):
        raw,scoped=encode(model,tokenizer,rows)
    args.output.mkdir(parents=True)
    expected=torch.tensor([row['label'] for row in rows])
    indices=[i for i,row in enumerate(rows) if row['split']=='train']
    trained={}
    outputs={'old_binary':old_distribution(raw,args.previous,prior)}
    for tag,x,factored in (('direct_raw',raw,False),('direct_scoped',scoped,False),('factor_scoped',scoped,True)):
        heads=[args.output/f'{tag}-{seed}.pt' for seed in SEEDS]
        outputs[tag]=torch.stack([fit(x,expected,indices,seed,path,factored=factored)
                                  for seed,path in zip(SEEDS,heads,strict=True)]).mean(0)
        trained.update({path.name:sha(path) for path in heads})
    arms={}
    for tag,probs in outputs.items():
        cut=-1. if tag=='old_binary' else calibration(rows,probs)
        arms[tag]=dict(cut=cut,raw=measure(rows,decide(probs,-1.)),
                       calibrated=measure(rows,decide(probs,cut)))
        current=arms[tag]['calibrated']
        print(tag,cut,current['summary'],current['paired'],flush=True)
    state_path=args.output/'assessment-state.pt'
    persistence=snapshot(state_path)
    trained[state_path.name]=sha(state_path)
    if identity!=frozen_digest(runtime.organism,runtime.state) or any(sha(path)!=digest for path,digest in digests.items()):
        raise ValueError('An audited input or individual changed')
    store_json(args.output/'result.json',
               dict(arms=arms,counts=dict(Counter(f'{row["split"]}/{row["kind"]}/{row["label"]}' for row in rows)),
                    state=persistence,heads=trained,
                    sources={str(path):value for path,value in digests.items()},individual_sha256=identity,
                    seconds=perf_counter()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','crosswoz','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
