"""Audit typed condition memory on fixed CrossWOZ sources and scoped state sequences."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F

from scripts.audit_spora_action_candidate_binding import (
    ARCHIVE_HASHES, FILES, MODEL, SEEDS, AutoTokenizer, capture, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_condition_evidence import ConditionEvidenceReadout, ConditionEvidenceState, ConditionStatus


ALIASES = {
    '叫醒服务': ('叫醒',),
    '会议室': ('会议室', '会议场所'),
    '健身房': ('健身房', '健身室'),
    '桑拿': ('桑拿',),
    '收费停车位': ('收费停车位', '收费停车', '付费停车'),
    '早餐服务': ('早餐',),
    '早餐服务免费': ('免费早餐', '早餐免费', '早餐是免费的'),
    '中式餐厅': ('中式餐厅', '中餐厅'),
    '暖气': ('暖气', '供暖'),
    '洗衣服务': ('洗衣',),
    '接待外宾': ('外宾',),
    '租车': ('租车',),
    '免费国内长途电话': ('免费国内长途', '国内长途电话', '国内长途'),
    '室内游泳池': ('室内游泳池', '室内泳池'),
    '室外游泳池': ('室外游泳池', '室外泳池'),
    '接机服务': ('接机',),
    '接站服务': ('接站',),
    '吹风机': ('吹风机', '电吹风'),
}
KEYS = {name: index for index, name in enumerate(ALIASES)}

# Canonical display names come from the source's hotel name fields. An implicit
# address is accepted only from the immediately preceding user turn.
HOTEL = ('Inform','酒店','名称')


def hotel_names(turn):
    return {value for act,domain,slot,value in turn['dialog_act']
            if (act,domain,slot)==HOTEL and value and value in turn['content']}


def evidence_rows(directory):
    archives = {name: directory/f'{name}.json.zip' for name in ARCHIVE_HASHES}
    rows = []
    texts = set()
    for part, archive in archives.items():
        if sha(archive) != ARCHIVE_HASHES[part]:
            raise ValueError(f'Unexpected data for {part}')
        with ZipFile(archive) as bundle:
            docs = json.loads(bundle.read(f'{part}.json'))
        pending = {}
        for key, doc in docs.items():
            messages = doc['messages']
            for index, turn in enumerate(messages):
                if turn['role'] != 'sys':
                    continue
                source = turn['content']
                attrs = {slot.removeprefix('酒店设施-'): sign
                         for act,domain,slot,sign in turn['dialog_act']
                         if act=='Inform' and domain=='酒店' and slot.startswith('酒店设施-') and sign in ('是','否')}
                if not attrs:
                    continue
                explicit = hotel_names(turn)
                if len(explicit)>1:
                    continue
                entities = explicit
                if not entities and index and messages[index-1]['role']=='usr':
                    entities = hotel_names(messages[index-1])
                address = next(iter(entities)) if len(entities)==1 else None
                if part!='train' and address is None:
                    continue
                anchor = source.index(address) if explicit else 0
                for match in re.finditer(r'[^，。！？；,.!?;]+', source):
                    # An attribute before the hotel was introduced may describe
                    # a different property, such as the facilities in cheaper hotels.
                    if match.end()<=anchor:
                        continue
                    text = match.group().strip()
                    matches=[field for field,aliases in ALIASES.items() if any(alias in text for alias in aliases)]
                    if '早餐服务免费' in matches:
                        matches.remove('早餐服务')
                    if len(matches)!=1 or matches[0] not in attrs:
                        continue
                    field=matches[0]
                    polarity=attrs[field]=='是'
                    norm=re.sub(r'\s+','',text)
                    existing=pending.get(norm)
                    record=dict(split=part, text=text, field=field, polarity=polarity,
                                candidate=address, reference=f'{part}/{key}/{index}', source=source,
                                clause=(match.start(),match.end()), named_in_observation=bool(explicit))
                    if existing and (existing['field'],existing['polarity']) != (field,polarity):
                        pending[norm]=dict(existing,ambiguous=True)
                    elif not existing:
                        pending[norm]=record
        for norm, row in pending.items():
            if norm not in texts and not row.get('ambiguous'):
                texts.add(norm)
                rows.append(row)
    partitions=Counter(row['split'] for row in rows)
    if partitions['train']<100 or not partitions['val'] or not partitions['test']:
        raise ValueError(f'Insufficient explicit or locally scoped clauses {partitions}')
    return rows,archives


def fit(x, y, z, indices, seed, path):
    torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed)
    head=ConditionEvidenceReadout(x.shape[-1],len(KEYS))
    optimizer=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.04)
    indices=torch.tensor(indices)
    for _ in range(200):
        batch=indices[torch.randint(len(indices),(24,),generator=generator)]
        field,polarity=head(x[batch])
        loss=F.cross_entropy(field,y[batch])+F.cross_entropy(polarity,z[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    atomic_save(head.state_dict(),path)
    restored=ConditionEvidenceReadout(x.shape[-1],len(KEYS))
    restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        values=restored(x)
        if not all(torch.equal(a,b) for a,b in zip(values,head(x),strict=True)):
            raise ValueError('A reloaded evidence head changed its output')
    return values


SIBLINGS = {
    '早餐服务': '早餐服务免费', '早餐服务免费': '早餐服务',
    '室内游泳池': '室外游泳池', '室外游泳池': '室内游泳池',
    '接机服务': '接站服务', '接站服务': '接机服务',
    '会议室': '桑拿', '收费停车位': '租车', '健身房': '室内游泳池',
}


def calibration(rows, fields, polarities, confidence):
    examples=[i for i,row in enumerate(rows) if row['split']=='val']
    values=sorted({float(confidence[i]) for i in examples})
    options=[-1.,*((a+b)/2 for a,b in zip(values,values[1:])),1.]
    def score(threshold):
        false_positive=correct=0
        for i in examples:
            if float(confidence[i])>threshold:
                matched=(int(fields[i])==KEYS[rows[i]['field']]
                         and bool(polarities[i])==rows[i]['polarity'])
                false_positive+=int(bool(polarities[i]) and not matched)
                correct+=int(matched)
        return -false_positive,correct,-threshold
    return max(options,key=score)


def case_reports(rows, fields, polarities, confidence, threshold):
    stats={}
    out=[]
    for i,row in enumerate(rows):
        if row['split']=='train':
            continue
        field=KEYS[row['field']]
        observed=(field,ConditionStatus.VERIFIED if row['polarity'] else ConditionStatus.DENIED)
        named_position=(KEYS[SIBLINGS[row['field']]] if row['field'] in SIBLINGS
                        else (field+1)%len(KEYS))
        prediction=(int(fields[i]),ConditionStatus.VERIFIED if bool(polarities[i]) else ConditionStatus.DENIED)
        active=float(confidence[i])>threshold
        status=observed[1]
        row_stats=stats.setdefault(row['split'],Counter())
        row_stats.update(clauses=1,field=int(prediction[0]==field),
                         polarity=int(prediction[1]==status),
                         joint=int(prediction==observed),written=int(active),
                         correct_written=int(active and prediction==observed))
        modes={'global': (False,False,observed), 'candidate_only': (True,False,observed),
               'typed_source_labels': (True,True,observed),
               'typed_alias': (True,True,(field,prediction[1])),
               'typed_neural': (True,True,prediction if active else None)}
        assertions={}
        probes=((0,field,status),(1,field,ConditionStatus.UNKNOWN),
                (0,named_position,ConditionStatus.UNKNOWN))
        for name,(bind_entity,bind_requirement,write) in modes.items():
            memory=ConditionEvidenceState(2 if bind_entity else 1, len(KEYS) if bind_requirement else 1)
            if write is not None:
                memory.observe(0,write[0] if bind_requirement else 0,write[1],7)
            results=[memory.resolve(candidate if bind_entity else 0,req if bind_requirement else 0)
                     for candidate,req,_ in probes]
            row_stats.update({
                f'{name}_answer':int(results[0]==status),
                f'{name}_false_verify':sum(got==ConditionStatus.VERIFIED and expected!=ConditionStatus.VERIFIED
                                           for got,(_,_,expected) in zip(results,probes,strict=True)),
                f'{name}_all':int(all(got==expected for got,(_,_,expected) in zip(results,probes,strict=True))),
            })
            assertions[name]=[int(x) for x in results]
        out.append(dict(**row,neighbour_condition=list(KEYS)[named_position],predicted_field=list(KEYS)[prediction[0]],
                        predicted_polarity=int(prediction[1]),accepted=active,certainty=float(confidence[i]),
                        addresses=assertions))
    return dict(summary=stats,details=out)


def persistence(path):
    state=ConditionEvidenceState(2,len(KEYS))
    property_a,property_b=(KEYS[name] for name in ('早餐服务','早餐服务免费'))
    # Use deliberately conflicting same-candidate or same-condition observations.
    state.observe(0,property_a,ConditionStatus.VERIFIED,3)
    state.observe(1,property_a,ConditionStatus.DENIED,7)
    state.observe(0,property_b,ConditionStatus.DENIED,8)
    snapshots=dict(before=state.permits(0,property_a),other=state.permits(1,property_a),
                   sibling=state.permits(0,property_b),too_old=state.permits(0,property_a,since=4))
    atomic_save(state.state_dict(),path)
    restored=ConditionEvidenceState(2,len(KEYS))
    restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    if not all(torch.equal(old,new) for old,new in zip(state.buffers(),restored.buffers(),strict=True)):
        raise ValueError('Scoped evidence did not survive reload')
    restored.observe(0,property_a,ConditionStatus.DENIED,9)
    dropped=not restored.observe(0,property_a,ConditionStatus.VERIFIED,6)
    snapshots.update(stale_observation_ignored=dropped,after_correction=restored.permits(0,property_a),
                     checkpoint_bytes=path.stat().st_size,
                     tensor_bytes=sum(buffer.element_size()*buffer.numel() for buffer in state.buffers()))
    if snapshots['before'] is not True or not dropped or any(
        snapshots[key] for key in ('other','sibling','too_old','after_correction')
    ):
        raise ValueError('Evidence address or correction isolation failed')
    return snapshots


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started=perf_counter()
    torch.set_num_threads(2)
    rows,archives=evidence_rows(args.crosswoz)
    reference=args.previous/'result.json'
    baseline=json.loads(reference.read_text(encoding='utf-8'))
    weights=(args.checkpoint,*(MODEL/name for name in FILES),
             *(root/name for root in args.layers for name in ('attention.pt','comparison.json')))
    files=(*archives.values(),*weights,reference,Path(__file__),
           Path(__file__).parents[1]/'spora/research_condition_evidence.py')
    digests={path:sha(path) for path in files}
    known={Path(path).resolve():checksum for path,checksum in baseline['sources'].items()}
    if any(known.get(path.resolve())!=digests[path] for path in weights):
        raise ValueError('Expected the verified SPORA parent and two recurrent weights')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=load_full_streamed(stage_output_projection=True)
    runtime=load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    decoder=runtime.decoder.eval().requires_grad_(False)
    individual=frozen_digest(runtime.organism,runtime.state)
    if individual!=baseline['individual_sha256']:
        raise ValueError('Wrong individual')
    layers=load_recurrent_replacements(decoder,args.layers,digests[args.checkpoint])
    if tuple(layers)!=(19,22):
        raise ValueError('Expected two recurrent replacements')
    with using(layers,'recurrent'):
        features,present,_=capture(model,tokenizer,rows)
    lengths=present.sum(dim=1)
    x=torch.cat((features.sum(dim=1)/lengths[:,None],features[torch.arange(len(rows)),lengths-1]),dim=-1)
    expected=torch.tensor([KEYS[row['field']] for row in rows])
    truth=torch.tensor([int(row['polarity']) for row in rows])
    training=[i for i,row in enumerate(rows) if row['split']=='train']
    args.output.mkdir(parents=True)
    files=[args.output/f'evidence-{seed}.pt' for seed in SEEDS]
    runs=[fit(x,expected,truth,training,seed,path) for seed,path in zip(SEEDS,files,strict=True)]
    field,polarity=[torch.stack(values).mean(0).softmax(-1).max(dim=-1) for values in zip(*runs,strict=True)]
    confidence=(field.values*polarity.values).tolist()
    cutoff=calibration(rows,field.indices,polarity.indices,confidence)
    result=case_reports(rows,field.indices,polarity.indices,confidence,cutoff)
    memory_file=args.output/'condition-state.pt'
    reload=persistence(memory_file)
    if individual!=frozen_digest(runtime.organism,runtime.state) or any(sha(path)!=val for path,val in digests.items()):
        raise ValueError('Corpus, weights, or original individual changed')
    store_json(args.output/'result.json',
               dict(evaluation=result,rows=Counter(row['split'] for row in rows),cutoff=cutoff,
                    schema=list(KEYS),state=reload,heads={path.name:sha(path) for path in (*files,memory_file)},
                    sources={str(path):checksum for path,checksum in digests.items()},individual_sha256=individual,
                    seconds=perf_counter()-started))
    print('cutoff',cutoff,result['summary'],reload,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','crosswoz','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
