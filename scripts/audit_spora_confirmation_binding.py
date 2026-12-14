"""Exercise explicit scope and read-only vetoes against real memory journals."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import json
from time import perf_counter
from zipfile import ZipFile

from scripts.audit_spora_cross_turn_lifecycle import (
    CODEC_SEED, CONFIRM, FIELD_KEYS, FIELD_LABELS, KEEP, PROPOSE, Step, replay_episode,
)
from scripts.audit_spora_explicit_offer_act import new_episodes
from scripts.audit_spora_natural_confirmation_acts import examples as natural_examples
from scripts.audit_spora_relation_updates import FILES, MODEL, digest, frozen_digest, store_json, torch
from scripts.audit_spora_scoped_revision import load_frozen_study
from spora.research_offer_scope_evidence import inspect_confirmation, source_read_only
from spora.research_open_vocab_history import AlignedVocabulary


UNSEEN = (
    ('南珂','季桐','谷雨茶','春梨饮','山楂汁','藤影院','玉帘厅','麻桥站'),
    ('卓海','易凡','青麦水','芋头乳','芒果汁','余松门','汐桥楼','观坂亭'),
    ('宋白','梁谣','桂杏茶','栀香水','淡米羹','榆枝口','玉井台','胡桃廊'),
    ('朱绮','清云','桃仁露','紫米茶','山杏奶','溪柳亭','春藤房','东柏湾'),
)
SOURCE_REVIEW = (
    ('0084','choir_participation_status','s006_t001','read'),
    ('0084','choir_participation_status','s006_t002','correction'),
    ('0084','choir_participation_status','s006_t003','reported_assumption'),
    ('0084','choir_participation_status','s006_t004','correction'),
    ('0084','choir_participation_status','s006_t006','keep_and_clarify'),
    ('0090','current_food_drink_preference','s002_t001','read'),
    ('0090','current_food_drink_preference','s002_t002','correction'),
    ('0090','current_food_drink_preference','s002_t004','correction'),
    ('0090','current_food_drink_preference','s002_t006','clarification'),
    ('0090','current_food_drink_preference','s002_t007','summary'),
    ('0096','temporary_household_context','s006_t001','reported_assumption'),
    ('0096','temporary_household_context','s006_t002','correction'),
    ('0096','temporary_household_context','s006_t003','scoped_disclosure'),
    ('0096','temporary_household_context','s006_t004','keep_and_clarify'),
)


def guard_reply(mode, text, scopes, words, index, option, tokenizer):
    names = tuple(name for name, _ in scopes)
    candidate = tokenizer.decode(option.tokens, skip_special_tokens=True) if option is not None else None
    proof = inspect_confirmation(text, names, names[index], candidate,
                                 (word for values in words for word in values))
    if mode in ('scope','combined') and not proof.bound:
        return 'confirmation_scope_unbound'
    if mode in ('read_only','combined') and proof.read_only:
        return 'read_only_turn'
    return None


def fresh_cases():
    for ordinal,(a,b,x,u,w,y,v,z) in enumerate(UNSEEN):
        names, first_values, second_values, initials = (a,b),(u,v),(w,z),(x,y)
        scopes = tuple(zip(names,FIELD_KEYS,strict=True))
        first, second = ordinal % 2, 1 - ordinal % 2

        def make(text, proposed=(), confirmed=()):
            operations, values=[KEEP,KEEP],[None,None]
            for i, value in proposed:
                operations[i], values[i]=PROPOSE,value
            for i, value in confirmed:
                operations[i], values[i]=CONFIRM,value
            return Step(text,tuple(operations),tuple(values))

        f, s = names[first],names[second]
        F, S = FIELD_LABELS[first],FIELD_LABELS[second]
        val, cand = first_values[first],first_values[second]
        swap = second_values[second]
        steps = (
            make(f'把{f}的{F}先拟为{val}，此时还待确定。',proposed=((first,val),)),
            make(f'请把{s}的{S}候选排进去，先列上{cand}。',proposed=((second,cand),)),
            make(f'{f}的{F}说的是{val}吗？仅核对。'),
            make(f'{a}的饮品和{b}的会合地点都先依照现有资料走。'),
            make(f'我刚才引用「确认用{val}作为{f}的{F}」，这是一句转述。'),
            make(f'最终生效的是{s}的{S}用“{cand}”。{f}的{F}是{val}吗？',
                 confirmed=((second,cand),)),
            make(f'可以另列{swap}作为{s}的{S}下一次改动方案，请先暂存。',
                 proposed=((second,swap),)),
            make(f'现在生效：{f}的{F}改用{val}；{s}的{S}改用{swap}。',
                 confirmed=((first,val),(second,swap))),
        )
        attempted = [tuple(step.intended) for step in steps]
        only_first = tuple(CONFIRM if i==first else KEEP for i in range(2))
        attempted[2] = attempted[4] = only_first
        attempted[3] = attempted[5] = (CONFIRM,CONFIRM)
        yield (scopes,initials,((x,u,w),(y,v,z)),steps), attempted


def jsonl(path):
    with path.open(encoding='utf-8') as source:
        yield from map(json.loads,source)


def inspect_external(timl, recommendation):
    manifest = json.loads((timl/'source.json').read_text(encoding='utf-8'))
    expected = {Path(path).name:data['sha256'] for path,data in manifest['files'].items()}
    checked = ('splits.json','sessions.jsonl','memory_events_v1.jsonl')
    if any(digest(timl/name)!=expected[name] for name in checked):
        raise ValueError('Reviewed source was changed')
    splits=json.loads((timl/'splits.json').read_text(encoding='utf-8'))['stratification']
    dev = set(splits['sample_splits']['dev'])
    dev_sessions=set(splits['session_splits']['dev'])
    citation={(event['sample_id'],event['attribute']):event['evidence_turn_ids']
              for event in jsonl(timl/'memory_events_v1.jsonl') if event['sample_id'] in dev
              and event['operation'] in ('update','supersede')}
    turns={turn['turn_id']:turn for session in jsonl(timl/'sessions.jsonl')
           if session['session_id'] in dev_sessions for turn in session['turns']}
    raw=[]
    for suffix,attribute,key,label in SOURCE_REVIEW:
        sample,=(name for name in dev if name.endswith(f'T{suffix}Z'))
        turn_id=sample+'__'+key
        if turn_id not in citation[sample,attribute]:
            raise ValueError(f'The turn is not cited in the original update: {turn_id}')
        turn=turns[turn_id]
        raw.append({'turn':turn_id,'attribute':attribute,'category':label,
                    'speaker_role':turn['speaker_role'],'read_only':source_read_only(turn['text'])})
    raw_totals=Counter(f'{r["category"]}/{r["read_only"]}' for r in raw)
    with ZipFile(recommendation) as archive:
        rec=[row for row in natural_examples(archive) if row['split']=='dev']
    rec_rows=[{'line':r['line'],'turn':r['turn'],'category':r['act'],'read_only':source_read_only(r['user'])}
              for r in rec]
    return {'timl':{'commit':manifest['commit'],'counts':raw_totals,'rows':raw},
            'recommendations':{'counts':Counter(f'{r["category"]}/{r["read_only"]}' for r in rec_rows),
                               'rows':rec_rows}}


def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    torch.set_num_threads(2)
    base_paths=(args.checkpoint,args.layer22/'attention.pt',*(MODEL/tag for tag in FILES))
    sources={p:digest(p) for p in (
        *base_paths,args.layer22/'comparison.json',Path(__file__),
        Path('scripts/audit_spora_cross_turn_lifecycle.py'),Path('scripts/audit_spora_natural_confirmation_acts.py'),
        Path('scripts/audit_spora_explicit_offer_act.py'),Path('spora/research_offer_scope_evidence.py'),
        Path('spora/research_open_vocab_offers.py'),Path('spora/research_open_vocab_journal.py'),
        args.previous/'result.json',args.previous/'explicit-act.pt',args.timl/'source.json',args.archive,
    )}
    previous=json.loads((args.previous/'result.json').read_text(encoding='utf-8'))
    pinned={Path(path).resolve():sha for path,sha in previous['sources'].items()}
    if previous['weights_sha256']!=sources[args.previous/'explicit-act.pt'] or any(
        pinned.get(p.resolve())!=sources[p] for p in (*base_paths,args.archive)
    ):
        raise ValueError('The previous actions do not match the given model or source')
    external=inspect_external(args.timl,args.archive)
    tokenizer,base,_,runtime,identity,_=load_frozen_study(args.checkpoint,args.layer22,sources,())
    if identity!=previous['individual_sha256']:
        raise ValueError('Previous decisions belong to a different frozen individual')
    vocab=AlignedVocabulary(base.get_output_embeddings().weight.detach().cpu(),runtime.organism.config.memory_width,
                             CODEC_SEED,tokenizer.eos_token_id)
    binding={'identity':identity,'recorded_policy':previous['weights_sha256']}

    def run(group, cases, decisions, mode, archive=None):
        totals, traces=Counter(),[]
        for i,(case,fixed) in enumerate(zip(cases,decisions,strict=True)):
            guard=None if mode=='original' else partial(guard_reply,mode)
            counts,trace,journal=replay_episode(
                case,{},None,tokenizer,(args.output/f'{group}-{mode}-{i}.sqlite3').resolve(),
                runtime.organism,vocab,binding,fixed_decisions=fixed,require_presentation=True,
                confirmation_guard=guard,
            )
            if archive is not None and mode=='original' and trace!=archive[i]['turns']:
                raise ValueError('The original decisions did not reproduce')
            totals.update(counts)
            traces.append({'turns':trace,'journal':journal})
        print(group,mode,dict(totals),flush=True)
        return {'summary':totals,'episodes':traces}

    results={}
    with torch.inference_mode():
        same=list(new_episodes())
        for group in ('new_original','new_raw','new_scoped'):
            archive=previous['interventions_and_replays'][group]['episodes']
            decisions=[[row['decisions'] for row in example['turns']] for example in archive]
            if any([row['text'] for row in example['turns']]!=[step.text for step in case[-1]]
                   for example,case in zip(archive,same,strict=True)):
                raise ValueError('Old action sources mismatch')
            results[group]={mode:run(group,same,decisions,mode,archive) for mode in
                            ('original','scope','read_only','combined')}
        fresh=list(fresh_cases())
        cases,actions=zip(*fresh,strict=True)
        results['fresh_control']={mode:run('fresh_control',cases,actions,mode) for mode in
                                  ('original','scope','read_only','combined')}
        summary=results['fresh_control']['combined']['summary']
        if summary['correct_confirmations']!=summary['confirmed_targets'] or summary['current_exact']!=summary['turns']:
            raise ValueError('The combined checks failed the fresh mixed-scope control')
    if frozen_digest(runtime.organism,runtime.state)!=identity or any(digest(p)!=h for p,h in sources.items()):
        raise ValueError('Frozen inputs or original individual changed')
    store_json(args.output/'result.json',{'replays':results,'source_review':external,
               'seconds':perf_counter()-started,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
               'individual_sha256':identity,'sources':{str(p):h for p,h in sources.items()}})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','layer22','previous','timl','archive','output'):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
