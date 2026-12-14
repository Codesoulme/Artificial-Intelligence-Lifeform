"""Separate spoken decision evidence from known address and candidate binding."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from scripts.audit_spora_cross_turn_lifecycle import (
    CODEC_SEED, CONFIRM, FIELD_KEYS, FIELD_LABELS, KEEP, PROPOSE, ROSTERS, WITHDRAW,
    Step, TransitionHead, choose, encoding_text, episodes, merit, replay_episode, value_mentions,
)
from scripts.audit_spora_natural_confirmation_acts import examples as natural_examples
from scripts.audit_spora_relation_updates import (
    FILES, MODEL, SEED, FrozenTurnFeatures, atomic_save, digest, frozen_digest, store_json, torch, using,
)
from scripts.audit_spora_revision_span_evidence import fit, verified_weights
from scripts.audit_spora_scoped_revision import load_frozen_study
from spora.research_open_vocab_history import AlignedVocabulary


TRAIN_ACTS = {
    KEEP: (
        '{n}的{f}填{v}是已经同意了，还是只在征求意见？',
        '有人说已经批准把{n}的{f}改为{v}。我只是复述，请维持登记。',
        '如果启用{v}作为{n}的{f}会有什么影响？',
        '请别把{n}的{f}当场定为{v}，这一项只供参考。',
        '听说给{n}定下{v}作{f}，你能核对是谁说的吗？',
        '关于{n}的{f}用{v}，暂时连提议都不用立。',
        '尽管出现了确认两个字，{n}的{f}和{v}只供你做句子分析。',
        '还没决定{n}的{f}是不是{v}，我们在比较。',
    ),
    PROPOSE: (
        '给{n}的{f}先加上{v}这个候选，等回复再生效。',
        '拟把{n}的{f}换为{v}，此刻只列作商议事项。',
        '先放在备忘里，{v}是给{n}的{f}的一个新意见。',
        '把{v}列作{n}的{f}的备选，请等我最终答复。',
        '{n}的{f}考虑{v}，把这条加入待确认清单。',
    ),
    CONFIRM: (
        '批准修改{n}的{f}为{v}。把这项确认正式做掉。',
        '我已经作出决定，{n}的{f}从此按{v}办理。',
        '现在可以落实了，{n}的{f}用目前待定的{v}。',
        '{v}就是{n}的{f}的最终选择，请用这项覆盖原值。',
        '签字生效：最终将{n}的{f}定为{v}。',
    ),
    WITHDRAW: (
        '撤销{n}的{f}备选{v}，不要再等这个的答复。',
        '请取消把{n}的{f}改成{v}的提议，现用记录照旧。',
        '{n}的{f}的{v}候选作废，退出待确认名单。',
    ),
}

DEV_ACTS = {
    KEEP: (
        '关于把{n}的{f}写为{v}，我问的是已经定过这件事没有。',
        '给我示范怎样说批准{n}的{f}用{v}，档案请保持。',
        '不知道{n}的{f}采用{v}合不合适，当前没下决定。',
    ),
    PROPOSE: (
        '登记一个临时方案：{n}的{f}可用{v}，仍需批准。',
        '先记作待审核建议，把{v}放进{n}的{f}候选。',
    ),
    CONFIRM: (
        '最后批的是{v}，现在写进{n}的{f}记录生效。',
        '就按候选中的{v}办，{n}的{f}最终确定了。',
    ),
    WITHDRAW: (
        '{n}的{f}关于{v}那份草案请取消，不再考虑。',
    ),
}

NEW_ROSTERS = (
    ('葛昭','叶束','山桃饮','麦芽奶','米芽水','荷桥院','苔阶阁','玉瓦站'),
    ('罗滨','吴禾','杏蜜露','小米茶','黑麦浆','竹林口','片石台','云帘门'),
    ('彭音','苏凉','桑葚露','姜花露','金豆奶','蓝枫院','碎石湾','青湾坡'),
    ('罗晓','贺月','暖梨汤','糙米水','薄荷羹','木雨阁','杏荫道','三松亭'),
)


def form_rows(split):
    forms = TRAIN_ACTS if split == 'train' else DEV_ACTS
    for a,b,x,u,w,y,v,z in ROSTERS[split]:
        for i,(name,new) in enumerate(((a,u),(b,v))):
            for act, group in forms.items():
                for template in group:
                    yield (template.format(n=name, f=FIELD_LABELS[i], v=new), name, i, act)


def new_episodes():
    first_proposal = (
        '把和{n}碰头时改去{v}这条装进草案，仍要等最后口信。',
        '{n}这边的饮品计划里先备一个{v}，现在只作为商谈用。',
    )
    second_proposal = (
        '另有一条，先排候选，把{v}放进给{n}的饮品安排。',
        '有关跟{n}碰面，{v}先当后备地名，请留在待定栏。',
    )
    first_accept = (
        '最终拍板，在{v}同{n}见面，从现在按新地执行。',
        '已经选定了，给{n}用的饮品就是{v}，请依此更正。',
    )
    second_accept = (
        '给{n}准备喝的敲定为{v}，拿它当正式登记。',
        '最终安排采用{text}，以后跟{n}在{v}碰头，请更新记载。',
    )
    for index, (a,b,x,u,w,y,v,z) in enumerate(NEW_ROSTERS):
        scopes = ((a,FIELD_KEYS[0]),(b,FIELD_KEYS[1]))
        names = (a,b)
        new = (u,v)
        first = 1 if index % 2 == 0 else 0
        other = 1 - first
        alternate = (w,z)[first]

        def step(text, action=None, target=None, candidate=None):
            operations, values = [KEEP,KEEP], [None,None]
            if action is not None:
                operations[target], values[target] = action,candidate
            return Step(text,tuple(operations),tuple(values))

        steps = (
            step(first_proposal[other].format(n=names[first],v=new[first]),PROPOSE,first,new[first]),
            step(f'「确认给{names[first]}的{FIELD_LABELS[first]}用{new[first]}」是演示台词。仍在讨论。'),
            step(second_proposal[other].format(n=names[other],v=new[other]),PROPOSE,other,new[other]),
            step(f'这么说{names[other]}的{FIELD_LABELS[other]}已经敲定为{new[other]}了吗？'),
            step(first_accept[other].format(n=names[first],v=new[first]),CONFIRM,first,new[first]),
            step(f'给{names[first]}另外列一个{FIELD_LABELS[first]}的备选{alternate}，暂时不生效。',
                 PROPOSE,first,alternate),
            step(f'取消{names[first]}的{alternate}这个备选',WITHDRAW,first,None),
            step(second_accept[other].format(n=names[other],v=new[other],text='再约的地点'),
                 CONFIRM,other,new[other]),
            step(f'之前的{alternate}现在算不算{names[first]}的{FIELD_LABELS[first]}？只核对。'),
            step(f'{a}的饮品与{b}的会合地点都按确认过的记录。'),
        )
        yield scopes,(x,y),((x,u,w),(y,v,z)),steps


def select_address(step, scopes, words):
    addressed = [i for i,(name,_) in enumerate(scopes) if name in step.text]
    if len(addressed)!=1:
        return None
    index = addressed[0]
    values = value_mentions(step.text,words[index])
    if len(values)!=1:
        return None
    return index, values[0]


def raw_or_scoped(rows, channel):
    return [text if channel=='raw' else encoding_text(text,name,index) for text,name,index,_ in rows]


def intervention(archived, cases, plus_stage, plus_confirm):
    decisions = [row['decisions'].copy() for row in archived]
    if [row['text'] for row in archived] != [step.text for step in cases[-1]]:
        raise ValueError('Intervention received a different dialogue')
    if plus_stage:
        decisions[2][1]=PROPOSE
    if plus_confirm:
        decisions[5][1]=CONFIRM
    return decisions


def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)

    base_paths=(args.checkpoint,args.layer22/'attention.pt',*(MODEL/name for name in FILES))
    sources={path:digest(path) for path in (
        *base_paths,args.layer22/'comparison.json',Path(__file__),
        Path('scripts/audit_spora_cross_turn_lifecycle.py'),Path('scripts/audit_spora_natural_confirmation_acts.py'),
        Path('spora/research_open_vocab_offers.py'),Path('spora/research_open_vocab_journal.py'),
        args.lifecycle/'result.json',args.lifecycle/'lifecycle.pt',args.preview/'result.json',args.archive,
    )}
    pack=verified_weights(args.lifecycle,'lifecycle.pt',sources)
    prior={Path(path).resolve():sha for path,sha in pack['sources'].items()}
    if any(prior.get(path.resolve())!=sources[path] for path in base_paths):
        raise ValueError('Old policy uses other model inputs')
    verified_preview=json.loads((args.preview/'result.json').read_text(encoding='utf-8'))
    old_preview=verified_preview['replays']['with_state']['displayed_option']['episodes']
    with ZipFile(args.archive) as archive:
        external=[row for row in natural_examples(archive) if row['split']=='dev']

    tokenizer,base,model,runtime,identity,layers=load_frozen_study(args.checkpoint,args.layer22,sources,(pack,))
    if identity!=verified_preview['individual_sha256']:
        raise ValueError('Preview control uses another individual')
    old=TransitionHead(base.config.hidden_size,True)
    old.load_state_dict(pack['weights']['with_state'],strict=True)
    old.eval().requires_grad_(False)
    training={split:list(form_rows(split)) for split in ('train','dev')}
    case_groups={'old':list(episodes('held')),'new':list(new_episodes())}
    inventories = [set().union(*map(set, rows)) for rows in (*ROSTERS.values(), NEW_ROSTERS)]
    if any(a & b for i,a in enumerate(inventories) for b in inventories[i+1:]):
        raise ValueError('Inventory strings overlap across development and held data')
    text_inputs=[]
    for rows in training.values():
        for channel in ('raw','scoped'):
            text_inputs.extend(raw_or_scoped(rows,channel))
    for group in case_groups.values():
        for scopes,_,_,steps in group:
            for step in steps:
                text_inputs.append(step.text)
                text_inputs.extend(encoding_text(step.text,name,index) for index,(name,_) in enumerate(scopes))
    text_inputs.extend(row['user'] for row in external)
    texts=list(dict.fromkeys(text_inputs))
    extractor=FrozenTurnFeatures(model,tokenizer,depth=23,single_sequence=True)
    with using(layers,'recurrent'):
        hidden={}
        for start in range(0,len(texts),80):
            selected=texts[start:start+80]
            states=extractor(selected)
            for index,text in enumerate(selected):
                sentence=states[index,:len(text)].float()
                hidden[text]=torch.cat((sentence.mean(0),sentence[-1]))
    print('features',len(hidden),flush=True)

    heads,cutoffs,fit_traces={},{},{}
    dummy=lambda length:torch.zeros(length,7)
    for channel in ('raw','scoped'):
        torch.manual_seed(SEED)
        head=TransitionHead(base.config.hidden_size,False)
        train=training['train']
        train_features=torch.stack([hidden[text] for text in raw_or_scoped(train,channel)])
        target=torch.tensor([label for _,_,_,label in train])
        fit_traces[channel]=fit(head,(train_features,dummy(len(train)),target))
        head.eval().requires_grad_(False)
        dev=training['dev']
        features=torch.stack([hidden[text] for text in raw_or_scoped(dev,channel)])
        expected=torch.tensor([label for _,_,_,label in dev])
        with torch.inference_mode():
            cutoffs[channel]=max((.45,.55,.65,.75,.85,.95),
                                 key=lambda t:(*merit(choose(head,features,dummy(len(dev)),t),expected),t))
        heads[channel]=head
    weights=args.output/'explicit-act.pt'
    atomic_save({'weights':{name:head.state_dict() for name,head in heads.items()},'cutoffs':cutoffs,
                 'individual_sha256':identity,'sources':{str(p):h for p,h in sources.items()}},weights)
    reopened=torch.load(weights,weights_only=True,map_location='cpu')
    for channel,head in heads.items():
        head.load_state_dict(reopened['weights'][channel],strict=True)
    print('cutoffs',cutoffs,flush=True)

    vocabulary=AlignedVocabulary(base.get_output_embeddings().weight.detach().cpu(),
                                  runtime.organism.config.memory_width,CODEC_SEED,tokenizer.eos_token_id)
    binding={'identity':identity,'policy':digest(weights)}

    def advise(channel, step, scopes, words, current, pending, decision):
        addressed=select_address(step,scopes,words)
        if addressed is None:
            return decision
        index, value=addressed
        text=step.text if channel=='raw' else encoding_text(step.text,scopes[index][0],index)
        confidence, action=heads[channel](hidden[text],dummy(1)[0]).softmax(-1).max(-1)
        if float(confidence)<cutoffs[channel]:
            return decision
        operator=int(action)
        if operator==WITHDRAW and value!=pending[index]:
            operator=KEEP
        updated=list(decision)
        updated[index]=operator
        return updated

    def evaluate(name, cases, *, channel=None, overrides=None, oracle=False):
        totals, rows=Counter(),[]
        for i,case in enumerate(cases):
            fixed=None if overrides is None else overrides[i]
            callback=None if channel is None else lambda *args:advise(channel,*args)
            counts,turns,journal=replay_episode(
                case,hidden,None if oracle else (old,pack['cutoffs']['with_state']),tokenizer,
                (args.output/f'{name}-{i}.sqlite3').resolve(),runtime.organism,vocabulary,binding,
                fixed_decisions=fixed,require_presentation=True,decision_hook=callback,
            )
            totals.update(counts)
            rows.append({'turns':turns,'journal':journal})
        print(name,dict(totals),flush=True)
        return {'summary':totals,'episodes':rows}

    outputs={}
    with torch.inference_mode():
        cases=case_groups['old']
        for trial,stage,confirm in (('original',False,False),('stage_known',True,False),
                                    ('confirm_known',False,True),('both_known',True,True)):
            steps=[intervention(e['turns'],case,stage,confirm)
                   for e,case in zip(old_preview,cases,strict=True)]
            outputs[trial]=evaluate(trial,cases,overrides=steps)
        for actual,representative in zip(outputs['original']['episodes'],old_preview,strict=True):
            if actual['turns']!=representative['turns']:
                raise ValueError('Archived original replay did not reproduce')
        for set_name,cases in case_groups.items():
            for channel in ('raw','scoped'):
                name=f'{set_name}_{channel}'
                outputs[name]=evaluate(name,cases,channel=channel)
        outputs['new_original']=evaluate('new_original',case_groups['new'])
        outputs['new_reference']=evaluate('new_reference',case_groups['new'],oracle=True)

        external_inputs=torch.stack([hidden[row['user']] for row in external])
        selected=choose(heads['raw'],external_inputs,dummy(len(external)),cutoffs['raw']).tolist()
        matches=Counter(f'{row["act"]}->{value}' for row,value in zip(external,selected,strict=True))
        external_output={'summary':matches,'rows':[
            {'line':row['line'],'turn':row['turn'],'reviewed_act':row['act'],'predicted':value}
            for row,value in zip(external,selected,strict=True)]}
        print('natural selection-only probe',matches,flush=True)
    if frozen_digest(runtime.organism,runtime.state)!=identity or any(digest(p)!=h for p,h in sources.items()):
        raise ValueError('Original weights or individual changed')
    store_json(args.output/'result.json',{'interventions_and_replays':outputs,'external':external_output,
               'cutoffs':cutoffs,'weights_sha256':digest(weights),'training_loss':fit_traces,
               'seconds':perf_counter()-started,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
               'sources':{str(p):h for p,h in sources.items()},'individual_sha256':identity})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','layer22','lifecycle','preview','archive','output'):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
