"""Evaluate cancellation, changed choices, and scoped deferrals on a frozen SPORA model."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts.audit_spora_action_candidate_binding import (
    BRANCHES, FILES, MODEL, SEEDS, AutoTokenizer, capture, collect as prior_data,
    frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_decision_events import DecisionEvent as Event, DecisionEventHead, current_decision


# Each example gives user turns, reviewed evidence (turn, phrase, event, candidate),
# initial decision, offered focus, and expected final decision. None means unknown.
TRAIN = (
    (('那我就选{a}吧，等等，还是先别定了。',),
     ((0,'那我就选{a}吧',Event.PICK,0),(0,'还是先别定了',Event.DEFER_FOCUS,None)), None,None,None),
    (('我觉得{a}还行，也想去{b}，不过还没定。',),
     ((0,'不过还没定',Event.DEFER_FOCUS,None),), None,None,None),
    (('我选{a}。','还是改成{b}吧。'),
     ((0,'我选{a}',Event.PICK,0),(1,'还是改成{b}吧',Event.PICK,1)), None,None,1),
    (('暂时先不定。','现在决定就去{a}。'),
     ((0,'暂时先不定',Event.DEFER_FOCUS,None),(1,'现在决定就去{a}',Event.PICK,0)), None,None,0),
    (('我决定住{a}，{b}那家暂时别订。',),
     ((0,'我决定住{a}',Event.PICK,0),(0,'{b}那家暂时别订',Event.DEFER_NAMED,1)), None,None,0),
    (('我决定住{a}，{a}那家暂时别订。',),
     ((0,'我决定住{a}',Event.PICK,0),(0,'{a}那家暂时别订',Event.DEFER_NAMED,0)), None,None,None),
    (('{b}先不用订，{a}就这么定了。',),
     ((0,'{b}先不用订',Event.DEFER_NAMED,1),(0,'{a}就这么定了',Event.PICK,0)), None,None,0),
    (('如果还有空位，我就选{a}。',), (), None,None,None),
    (('既然还有空位，我就选{a}。',), ((0,'我就选{a}',Event.PICK,0),), None,None,0),
    (('我就选{a}，不过{b}的价格还没定下来。',),
     ((0,'我就选{a}',Event.PICK,0),), None,None,0),
    (('先不要给我地址。','我想问问{b}的早餐。'), (),0,None,0),
    (('这家我们先别订，我再考虑一下。',),
     ((0,'这家我们先别订',Event.DEFER_FOCUS,None),(0,'我再考虑一下',Event.DEFER_FOCUS,None)),0,1,0),
    (('这家我们先别订，我再考虑一下。',),
     ((0,'这家我们先别订',Event.DEFER_FOCUS,None),(0,'我再考虑一下',Event.DEFER_FOCUS,None)),0,0,None),
    (('我选{a}吧。','等等，还不想定下来。'),
     ((0,'我选{a}吧',Event.PICK,0),(1,'还不想定下来',Event.DEFER_FOCUS,None)),None,None,None),
    (('帮我听听{a}怎么样，还有{b}我也想了解。',), (),None,None,None),
)
HELD = (
    (('我就住{a}了，慢着，这事先搁一搁。',),
     ((0,'我就住{a}了',Event.PICK,0),(0,'这事先搁一搁',Event.DEFER_FOCUS,None)),None,None,None),
    (('我先确定去{a}。','改主意了，换成{b}好了。'),
     ((0,'我先确定去{a}',Event.PICK,0),(1,'换成{b}好了',Event.PICK,1)),None,None,1),
    (('我下周选定{a}。','{b}的安排先往后放。'),
     ((0,'我下周选定{a}',Event.PICK,0),(1,'{b}的安排先往后放',Event.DEFER_NAMED,1)),None,None,0),
    (('我下周选定{a}。','{a}的安排先往后放。'),
     ((0,'我下周选定{a}',Event.PICK,0),(1,'{a}的安排先往后放',Event.DEFER_NAMED,0)),None,None,None),
    (('先别敲定。','我想过了，直接选{b}就好。'),
     ((0,'先别敲定',Event.DEFER_FOCUS,None),(1,'直接选{b}就好',Event.PICK,1)),None,None,1),
    (('要是还能加一位，我就订{a}。',), (),None,None,None),
    (('反正还能加一位，我就订{a}。',), ((0,'我就订{a}',Event.PICK,0),),None,None,0),
    (('我说定了就去{a}，{b}的营业时间倒还没定。',),
     ((0,'我说定了就去{a}',Event.PICK,0),),None,None,0),
    (('这一家我们晚点再拿主意。',), ((0,'这一家我们晚点再拿主意',Event.DEFER_FOCUS,None),),0,1,0),
    (('这一家我们晚点再拿主意。',), ((0,'这一家我们晚点再拿主意',Event.DEFER_FOCUS,None),),0,0,None),
    (('我最后还是选{b}了。','最多只能提前问问，先放着吧。'),
     ((0,'我最后还是选{b}了',Event.PICK,1),(1,'先放着吧',Event.DEFER_FOCUS,None)),None,None,None),
    (('到时路上能停车再说，{a}先不确认。',),
     ((0,'到时路上能停车再说',Event.DEFER_FOCUS,None),(0,'{a}先不确认',Event.DEFER_NAMED,0)),None,None,None),
    (('还是先不给别人打电话，只问一下{a}营业到几点。',), (),0,None,0),
    (('{a}我前些天住过了，{b}倒是挺想去的，可现在还没拿定主意。',),
     ((0,'可现在还没拿定主意',Event.DEFER_FOCUS,None),),None,None,None),
)
MUSIC = {
    'train': ((105,'暂时不想听了'),(232,'暂时不想听这首歌'),(328,'现在暂时不想听'),
              (421,'暂时不想听这一首'),(514,'算了吧'),(598,'暂时不想听这首歌')),
    'dev': ((176,'暂时不想听'),(373,'暂时不想听'),(615,'暂时不想听这个')),
    'test': ((69,'算了吧'),(84,'暂时不想听'),(173,'我暂时不想听这首歌哦'),
             (318,'暂时不想听这首歌'),(487,'暂时不想听'),(555,'暂时不想听'),
             (640,'暂时不想听'),(661,'我暂时不想听'),(702,'我暂时不想听这首歌'),
             (746,'暂时不想听呢')),
}
MUSIC_HASH = '14f1823f31d360cba6d3b72f1676cbe9e2bb449dfcebceefdc36fdccea2e6dba'


def clauses_for(text, names):
    bounds = [(start, start+len(name)) for name in names
              for start in (match.start() for match in re.finditer(re.escape(name),text))]
    breaks = [(match.start(),match.end()) for match in re.finditer(r'[，。！？；!?;]+',text)
              if not any(left <= match.start() < right for left,right in bounds)]
    return [(start,end) for start,end in zip([0,*(q for _,q in breaks)],
                                            [*(p for p,_ in breaks),len(text)],strict=True)
            if text[start:end].strip()]


def case(split, label, turns, names, annotated, initial, focus, expected):
    clauses = []
    for turn,text in enumerate(turns):
        for start,end in clauses_for(text,names):
            seen = tuple(name for name in names if name in text[start:end])
            clauses.append([turn,start,end,Event.IGNORE,seen,None])
    for turn,phrase,event,name in annotated:
        text = turns[turn]
        if text.count(phrase) != 1:
            raise ValueError(f'{label}: evidence is missing or repeated')
        start = text.index(phrase)
        matching = [item for item in clauses if item[0] == turn and item[1] <= start and
                    start+len(phrase) <= item[2]]
        if len(matching) != 1:
            raise ValueError(f'{label}: evidence crosses a clause boundary')
        item = matching[0]
        if item[3] != Event.IGNORE or (name is not None and item[4] != (name,)):
            raise ValueError(f'{label}: action evidence does not name a unique candidate')
        item[3],item[5] = event,name
    if current_decision(((item[3],item[5]) for item in clauses),initial,focus) != expected:
        raise ValueError(f'{label}: annotations do not imply the reviewed final state')
    return dict(split=split,label=label,turns=turns,clauses=clauses,initial=initial,focus=focus,expected=expected)


def authored_cases():
    cases=[]
    for part,pairs in BRANCHES.items():
        forms = TRAIN if part=='train' else HELD
        for uid,pair in enumerate(pairs):
            # Retain both name orders on test; calibration uses different names.
            for order,names in enumerate((pair,pair[::-1]) if part=='contrast' else (pair,)):
                mapping=dict(a=names[0],b=names[1])
                for j,(turns,marks,initial,focus,expected) in enumerate(forms):
                    def candidate(index):
                        return None if index is None else names[index]
                    cases.append(case(part,f'{part}/template/{uid}/{order}/{j}',
                                      tuple(text.format(**mapping) for text in turns),names,
                                      [(t,phrase.format(**mapping),action,candidate(i))
                                       for t,phrase,action,i in marks],
                                      candidate(initial),candidate(focus),candidate(expected)))
    return cases


def natural_cases(crosswoz,music):
    prior, archives = prior_data(crosswoz)
    cases=[]
    for item in prior:
        if '/template/' in item['label']:
            continue
        names = tuple(dict.fromkeys(name for _,_,name in item['mentions']))
        gold=item['gold']
        if gold:
            _,winner,start,end=gold
            marks=[(0,item['text'][start:end],Event.PICK,winner)]
            initial=None
        else:
            winner=initial=names[0]
            marks=[]
        cases.append(case(item['split'],item['label'],(item['text'],),names,marks,initial,None,winner))
    if sha(music)!=MUSIC_HASH:
        raise ValueError('Unexpected DuRecDial source')
    with ZipFile(music) as archive:
        for part,marks in MUSIC.items():
            docs=[json.loads(line) for line in archive.read(f'data/zh_{part}.txt').splitlines()]
            for line,phrase in marks:
                dialogue=docs[line-1]
                if not re.match(r'\[1\]\s*音乐\s*点播',dialogue['goal']):
                    raise ValueError('Expected user-initiated music dialogue')
                previous,text=[re.sub(r'\s+','',v) for v in dialogue['conversation'][3:5]]
                titles=[next(value for value in pair if value) for pair in
                        re.findall(r'《([^》]+)》|『([^』]+)』|“([^”]+)”',previous)]
                if len(titles)!=1 or not previous.startswith('[2]'):
                    raise ValueError('Expected one candidate in prior assistant recommendation')
                title=titles[0]
                split={'train':'train','dev':'val','test':'music'}[part]
                cases.append(case(split,f'durec/{part}/{line}/4',(text,),(title,),
                                  ((0,phrase,Event.DEFER_FOCUS,None),),title,title,None))
    return cases,archives


def features_for(model, tokenizer, cases):
    unique = list(dict.fromkeys(text for item in cases for text in item['turns']))
    features, _, offsets = capture(model, tokenizer, [dict(text=text) for text in unique])
    positions = {text: i for i,text in enumerate(unique)}
    vectors, targets = [], []
    for item in cases:
        states = []
        prior_turn = -1
        for turn,start,end,label,_,_ in item['clauses']:
            i = positions[item['turns'][turn]]
            selected = [index for index,(left,right) in enumerate(offsets[i]) if left < end and right > start]
            if not selected:
                raise ValueError(f'{item["label"]}: clause does not cover a token')
            state = features[i,selected]
            states.append(torch.cat((state.mean(0),state[-1],state.new_tensor([turn!=prior_turn]))))
            prior_turn = turn
        vectors.append(torch.stack(states))
        targets.append(torch.tensor([int(clause[3]) for clause in item['clauses']]))
    return (pad_sequence(vectors,batch_first=True),
            pad_sequence(targets,batch_first=True,padding_value=-100),len(unique))


def fit(vectors, targets, indices, seed, path, *, recurrent):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = DecisionEventHead(vectors.shape[-1],recurrent=recurrent)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.04)
    weights = torch.tensor([1.,2.8,3.5,3.0])
    indices=torch.tensor(indices)
    for _ in range(190):
        batch=indices[torch.randint(len(indices),(24,),generator=generator)]
        optimizer.zero_grad(set_to_none=True)
        scores=head(vectors[batch])
        loss=F.cross_entropy(scores.flatten(0,1),targets[batch].flatten(),weight=weights,ignore_index=-100)
        loss.backward()
        optimizer.step()
    atomic_save(head.state_dict(),path)
    restored=DecisionEventHead(vectors.shape[-1],recurrent=recurrent)
    restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        scores=restored(vectors)
        if not torch.equal(scores,head(vectors)):
            raise ValueError('Head scores changed when reloaded')
    return scores


def proposed(cases, scores):
    output = []
    for item, logit in zip(cases,scores,strict=True):
        events = []
        for clause,state in zip(item['clauses'],logit[:len(item['clauses'])],strict=True):
            names = clause[4]
            action = Event(1+int(state[1:].argmax()))
            target = None
            if action in (Event.PICK,Event.DEFER_NAMED):
                if len(names) != 1:
                    continue
                target = names[0]
            if action == Event.DEFER_FOCUS and names:
                continue
            events.append((clause[:3],action,target,float(state[int(action)]-state[0])))
        output.append(events)
    return output


def decode(item, predictions, pick, defer, *, scoped=True, use_defer=True):
    admitted = [
        (where,action,target,margin) for where,action,target,margin in predictions
        if (action == Event.PICK and margin > pick)
        or (use_defer and action != Event.PICK and margin > defer)
    ]
    return (current_decision(((event,name) for _,event,name,_ in admitted),
                             item['initial'],item['focus'],scoped=scoped),admitted)


def tally(rows, results, *, detailed):
    stats=Counter(total=0,correct=0,should_have_choice=0,correct_choice=0,wrong_active=0,
                  missing=0,wrong_clear=0,withdrawal_cases=0,withdrawal_correct=0)
    details=[]
    for item,(result,events) in zip(rows,results,strict=True):
        want=item['expected']
        withdrawal=(want is None and (item['initial'] is not None or any(clause[3] == Event.PICK
                                                                         for clause in item['clauses'])))
        stats.update(total=1,correct=int(result==want),should_have_choice=int(want is not None),
                     correct_choice=int(want is not None and result==want),
                     wrong_active=int(result is not None and result!=want),
                     missing=int(result is None and want is not None),
                     wrong_clear=int(result is None and item['initial'] is not None and want==item['initial']),
                     withdrawal_cases=int(withdrawal),withdrawal_correct=int(withdrawal and result is None))
        if detailed:
            details.append(dict(label=item['label'],turns=item['turns'],initial=item['initial'],
                                focus=item['focus'],expected=want,observed=result,
                                expected_events=[clause for clause in item['clauses'] if clause[3]],
                                predicted_events=events))
    return dict(counts=stats,details=details)


def thresholds(rows, outputs):
    calibration=[(row,events) for row,events in zip(rows,outputs,strict=True) if row['split']=='val']
    cases, vectors=zip(*calibration,strict=True)
    choices=[]
    candidates=[]
    for condition in (lambda action: action == Event.PICK, lambda action: action != Event.PICK):
        values=sorted({margin for events in vectors for _,action,_,margin in events if condition(action)})
        if not values:
            raise ValueError('Calibration has no candidate for an event family')
        candidates.append([values[0]-1, *[(a+b)/2 for a,b in zip(values,values[1:])],values[-1]+1])
    for pick in candidates[0]:
        for defer in candidates[1]:
            summary=tally(cases,(decode(item,events,pick,defer) for item,events in
                                 zip(cases,vectors,strict=True)),detailed=False)['counts']
            quality=(-summary['wrong_active']-summary['wrong_clear'],summary['correct'],
                     -summary['wrong_active'],pick,defer)
            choices.append((quality,pick,defer))
    _,pick,defer=max(choices)
    return pick,defer


def views(rows, results):
    output={}
    for split in ('val','test','replay','contrast','music'):
        selected=[(case,result) for case,result in zip(rows,results,strict=True) if case['split']==split]
        output[split]=tally(*zip(*selected,strict=True),detailed=True)
    return output


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started=perf_counter()
    torch.set_num_threads(2)
    rows,archives=natural_cases(args.crosswoz,args.music)
    rows+=authored_cases()
    baseline_file=args.previous/'result.json'
    baseline=json.loads(baseline_file.read_text(encoding='utf-8'))
    weights = (args.checkpoint,*(MODEL / name for name in FILES),
               *(root / name for root in args.layers for name in ('attention.pt','comparison.json')))
    files = (*archives.values(),args.music,baseline_file,*weights,Path(__file__),
             Path(__file__).parents[1] / 'spora/research_decision_events.py',
             Path(__file__).with_name('audit_spora_action_candidate_binding.py'))
    digests={path:sha(path) for path in files}
    known={Path(path).resolve():digest for path,digest in baseline['sources'].items()}
    if any(known.get(path.resolve()) != digests[path] for path in weights):
        raise ValueError('Backbone differs from the binding experiment')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=load_full_streamed(stage_output_projection=True)
    runtime=load_integrated_runtime(args.checkpoint,model,MODEL,disposable_base=True)
    decoder=runtime.decoder.eval().requires_grad_(False)
    identity=frozen_digest(runtime.organism,runtime.state)
    if identity != baseline['individual_sha256']:
        raise ValueError('The checkpoint no longer refers to the original individual')
    layers=load_recurrent_replacements(decoder,args.layers,digests[args.checkpoint])
    if tuple(layers)!=(19,22):
        raise ValueError('Expected the existing two recurrent layers')
    with using(layers,'recurrent'):
        vectors,targets,unique=features_for(model,tokenizer,rows)
    args.output.mkdir(parents=True)
    indices=[i for i,row in enumerate(rows) if row['split']=='train']
    arms,saved={},{}
    for tag,recurrent in (('local',False),('recurrent',True)):
        paths=[args.output/f'{tag}-{seed}.pt' for seed in SEEDS]
        runs=[fit(vectors,targets,indices,seed,path,recurrent=recurrent)
              for seed,path in zip(SEEDS,paths,strict=True)]
        saved.update({path.name:sha(path) for path in paths})
        logits=torch.stack(runs).mean(0)
        events=proposed(rows,logits)
        pick,defer=thresholds(rows,events)
        policies={'scoped':dict(scoped=True)}
        if recurrent:
            policies.update(unscoped=dict(scoped=False),pick_only=dict(scoped=True,use_defer=False))
        arms[tag]=dict(pick=pick,defer=defer)
        for policy,options in policies.items():
            result=[decode(case,predicted,pick,defer,**options)
                    for case,predicted in zip(rows,events,strict=True)]
            arms[tag][policy]=views(rows,result)
            print(tag,policy,{split:view['counts'] for split,view in arms[tag][policy].items()},flush=True)
    if identity!=frozen_digest(runtime.organism,runtime.state) or any(
        sha(path)!=digest for path,digest in digests.items()
    ):
        raise ValueError('An input or original individual changed')
    store_json(args.output/'result.json',
               dict(arms=arms,rows=Counter(case['split'] for case in rows),unique_user_turns=unique,heads=saved,
                    sources={str(path):digest for path,digest in digests.items()},
                    individual_sha256=identity,seconds=perf_counter()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','crosswoz','music','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('layers',nargs=2,type=Path)
    main(parser.parse_args())
