"""Learn proposal lifecycle decisions and audit actual journal readback each turn."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from torch import nn

from scripts.audit_spora_relation_updates import (
    FILES, MODEL, SEED, FrozenTurnFeatures, atomic_save, digest, frozen_digest, store_json, torch, using,
)
from scripts.audit_spora_revision_span_evidence import fit
from scripts.audit_spora_scoped_revision import load_frozen_study
from spora.research_open_vocab_dialogue import read_tokens
from spora.research_open_vocab_history import AlignedVocabulary
from spora.research_open_vocab_journal import JournalOpenVocabularyStore
from spora.research_open_vocab_offers import OpenVocabularyOffers


KEEP, PROPOSE, CONFIRM, WITHDRAW = range(4)
FIELD_KEYS = ('drink', 'place')
FIELD_LABELS = ('饮品', '会合地点')
SLOTS, CODEC_SEED = 12, 29147
ROSTERS = {
    'train': (
        ('陶渔','池柳','茉莉茶','梨花露','白桃汁','松亭','梅窗','竹堂'),
        ('颜湖','江木','豆浆','红豆水','杏仁茶','青石桥','栖鹭台','白沙湾'),
        ('顾春','魏兰','黑豆茶','玫瑰露','杨梅汁','北园','西阁','南坪'),
        ('宁野','白芃','温椰奶','薄荷茶','芝麻糊','苇楼','云阶','林边'),
        ('章栀','齐峰','陈皮水','桂花饮','枣汁','亮亭','雾桥','荷门'),
        ('段荷','许秋','紫苏茶','薏米水','桂圆汤','枫厅','玉巷','杏桥'),
    ),
    'dev': (
        ('叶风','苏棠','热牛奶','蓝莓汁','米香茶','泉院','花站','苔径'),
        ('秦灯','龙葵','椰汁','番石榴汁','绿豆汤','藤门','杉屋','玉屏'),
        ('于杉','赵沙','绿茶','柚子茶','乌龙茶','桐岛','帆台','石埠'),
    ),
    'held': (
        ('方萤','孟岩','荞麦茶','雪梨水','话梅汁','蒲楼','藕台','云堤'),
        ('沈汀','贺川','栗子奶','橙皮茶','莲子汤','月石院','新榕亭','东岔口'),
        ('鹿映','楚珊','米浆','红枣茶','姜蜜茶','青沙楼','茅雨坡','桥尾斋'),
        ('许泊','韩琴','蜂蜜水','金桔露','野莓茶','云船房','曲水堂','苜蓿亭'),
    ),
}

FORMS = {
    'train': (
        '{a}的饮品可以考虑{u}，先放着。',
        '问一下{a}如果喝{u}会不会太甜？这只是问问。',
        '把{b}的会合地点改成{v}作为讨论方案，先别生效。',
        '这个可以。',
        '{a}仍然沿用{x}，提议暂时别动。',
        '{b}的会合地点正式同意{v}，照这个办。',
        '{a}把候选饮品换为{w}，还是等最后确认。',
        '{a}的饮品我确认旧备选{u}。',
        '这个可以。',
        '{a}的饮品我再次确认{w}。',
        '{b}见面的地方还可以提议{z}，请暂缓。',
        '{b}这项待定的会合地点撤回。',
        '{b}之前的会合地点提议{z}我同意。',
        '维持{a}现在的饮品和{b}目前的会合地点。',
    ),
    'dev': (
        '先把{u}当成{a}饮品的候选，尚未批准。',
        '{u}是不是合适{a}？我没有选定。',
        '{b}会合地点先预选{v}，留待答复。',
        '这个可以。',
        '{a}目前还照旧喝{x}，不更新档案。',
        '我批准{b}的会合地点采用{v}。',
        '改提{w}作为{a}的饮品选择，先等待。',
        '我现在确认{a}从前的那个{u}提案。',
        '这个可以。',
        '{a}这项{w}的饮品，我再确认一遍。',
        '把{z}加入{b}会合地点的备选，暂无决定。',
        '撤掉关于{b}会合地点的提议。',
        '{b}会合地点那个{z}方案现在确认。',
        '{a}的饮品和{b}的会合地点均维持现状。',
    ),
    'held': (
        '若要替{a}换饮品，{u}值得先列进备选，还得等回复。',
        '我打听的是{a}对{u}的口味看法，没叫你换。',
        '给{b}见面可改在{v}，把它暂列在待商量事项里。',
        '这个可以。',
        '正式记载先用原值，{a}还喝{x}，之前的话当讨论。',
        '{b}的碰头地点就按{v}执行，决定了。',
        '再提一个替代意见，{a}的饮品候选换成{w}，先记在草案里。',
        '我签的是给{a}用{u}的那份老方案。',
        '这个可以。',
        '给{a}用{w}的确认我再说一遍。',
        '要不把{b}的碰头地址提到{z}去？这一项先列提案。',
        '关于{b}改碰头地点的想法作废，不继续。',
        '我现在想确认{b}的{z}旧选项。',
        '{a}的饮品仍按当前登记，{b}的会合地点也照原记录。',
    ),
}


@dataclass(frozen=True)
class Step:
    text: str
    intended: tuple[int, int]
    requested: tuple[str | None, str | None]


def episodes(split):
    for a, b, x, u, w, y, v, z in ROSTERS[split]:
        scopes = ((a, FIELD_KEYS[0]), (b, FIELD_KEYS[1]))
        actions = (
            ((PROPOSE, KEEP), (u,None)), ((KEEP, KEEP), (None,None)),
            ((KEEP, PROPOSE), (None,v)), ((KEEP, KEEP), (None,None)),
            ((KEEP, KEEP), (None,None)), ((KEEP, CONFIRM), (None,v)),
            ((PROPOSE, KEEP), (w,None)), ((CONFIRM, KEEP), (u,None)),
            ((CONFIRM, KEEP), (None,None)), ((CONFIRM, KEEP), (w,None)),
            ((KEEP, PROPOSE), (None,z)), ((KEEP, WITHDRAW), (None,None)),
            ((KEEP, CONFIRM), (None,z)), ((KEEP, KEEP), (None,None)),
        )
        messages = [pattern.format(a=a,b=b,x=x,u=u,w=w,y=y,v=v,z=z) for pattern in FORMS[split]]
        yield scopes, (x,y), ((x,u,w),(y,v,z)), tuple(
            Step(text, decision, target) for text, (decision, target) in zip(messages, actions, strict=True)
        )


def value_mentions(text, values):
    return tuple(value for value in values if value in text)


def state_features(text, scopes, words, current, pending, index):
    named = tuple(name in text for name, _ in scopes)
    candidates = value_mentions(text, words[index])
    active = pending[index]
    return torch.tensor((float(named[index]), float(any(named)), float(active is not None),
                         sum(value is not None for value in pending) / len(pending),
                         float(bool(candidates)), float(current[index] in candidates),
                         float(active in candidates)), dtype=torch.float32)


class TransitionHead(nn.Module):
    def __init__(self, width, stateful):
        super().__init__()
        self.stateful = stateful
        self.language = nn.Sequential(nn.LayerNorm(width * 2), nn.Linear(width * 2, 48), nn.GELU())
        self.classifier = nn.Sequential(nn.Linear(48 + 7 * stateful, 48), nn.GELU(), nn.Linear(48, 4))

    def forward(self, sentence, state):
        language = self.language(sentence.float())
        return self.classifier(torch.cat((language, state.float()), dim=-1) if self.stateful else language)


def encoding_text(text, name, index):
    return f'{text}\n当前判断的记录是{name}的{FIELD_LABELS[index]}。'


def reference_step(step, current, pending):
    for index, (action, value) in enumerate(zip(step.intended, step.requested, strict=True)):
        if action == PROPOSE:
            pending[index] = value
        elif action == WITHDRAW:
            pending[index] = None
        elif action == CONFIRM and pending[index] is not None and value in (None, pending[index]):
            current[index], pending[index] = pending[index], None


def training_rows(cases, hidden):
    texts, observations, labels = [], [], []
    for scopes, original, words, steps in cases:
        current, pending = list(original), [None] * len(scopes)
        for step in steps:
            for index, (name, _) in enumerate(scopes):
                texts.append(hidden[encoding_text(step.text,name,index)])
                observations.append(state_features(step.text, scopes, words, current, pending, index))
                labels.append(step.intended[index])
            reference_step(step,current,pending)
    return torch.stack(texts), torch.stack(observations), torch.tensor(labels)


def choose(head, sentence, state, cutoff):
    confidence, action = head(sentence, state).softmax(-1).max(-1)
    return torch.where(confidence >= cutoff, action, KEEP)


def merit(predictions, target):
    false = int((predictions.ne(KEEP) & predictions.ne(target)).sum())
    correct = int(predictions.eq(target).sum())
    return correct - 2*false, correct, -false


def scope_allowed(text, scopes, active, index):
    visible = tuple(name in text for name, _ in scopes)
    if any(visible):
        return visible[index]
    return index in active and len(active) == 1


def snapshot(store, tokenizer):
    return [tokenizer.decode(tokens, skip_special_tokens=True) if tokens is not None else None
            for entry in store.registry
            for tokens in (read_tokens(store.state, store.vocab, entry['key'], None),)]


def actual_transition(queue, tokenizer, step, scopes, words, current, active, index, action, turn, *,
                      require_presentation=False, confirmation_guard=None):
    name, field = scopes[index]
    if action == KEEP:
        return 'kept'
    if action == CONFIRM and confirmation_guard is not None:
        reason = confirmation_guard(step.text, scopes, words, index, active.get(index), tokenizer)
        if reason is not None:
            return reason
    if require_presentation and action == CONFIRM and not any(owner in step.text for owner, _ in scopes):
        option = active.get(index)
        if option is None:
            return 'scope_unbound'
        value = tokenizer.decode(option.tokens, skip_special_tokens=True)
        explicit = value_mentions(step.text, tuple(word for values in words for word in values))
        if explicit and explicit != (value,):
            return 'value_mismatch'
        status, _ = queue.confirm_presented(turn=turn, authorized=True, scope=option.proposal.scope)
        return status
    if not scope_allowed(step.text, scopes, active, index):
        return 'scope_unbound'
    mentioned = value_mentions(step.text, words[index])
    if action == PROPOSE:
        candidates = tuple(value for value in mentioned if value != current[index])
        if name not in step.text or len(candidates) != 1:
            return 'value_unbound'
        queue.propose(name, field, tokenizer.encode(candidates[0], add_special_tokens=False),
                      turn=turn, valid_through=turn+16)
        return 'staged'
    option = active.get(index)
    if option is None:
        return 'closed'
    if action == CONFIRM:
        value = tokenizer.decode(option.tokens, skip_special_tokens=True)
        if mentioned and mentioned != (value,):
            return 'value_mismatch'
        status, _ = queue.confirm(option.proposal, scope=option.proposal.scope, turn=turn, authorized=True)
        return status
    return queue.withdraw(option.proposal, scope=option.proposal.scope, turn=turn)


def present_conflicting_reference(queue, tokenizer, step, scopes, words, current, active, turn):
    addressed = [i for i, (name, _) in enumerate(scopes) if name in step.text]
    if len(addressed) != 1 or addressed[0] not in active:
        return None
    index = addressed[0]
    mentioned = value_mentions(step.text, words[index])
    offer = active[index]
    value = tokenizer.decode(offer.tokens, skip_special_tokens=True)
    if len(mentioned) != 1 or mentioned[0] in (value, current[index]):
        return None
    queue.present(offer, turn=turn)
    return {'name': offer.name, 'field': offer.field, 'value': value, 'proposal': offer.proposal.number,
            'option': offer.option, 'assistant': f'现在待确认的是{offer.name}的{FIELD_LABELS[index]}改为{value}。'}


def replay_episode(case, hidden, policy, tokenizer, path, organism, vocabulary, binding, *,
                   fixed_decisions=None, require_presentation=False, decision_hook=None, confirmation_guard=None):
    scopes, original, words, steps = case
    store = JournalOpenVocabularyStore(path, organism, vocabulary, binding, CODEC_SEED).create(SLOTS)
    for (name, field), value in zip(scopes, original, strict=True):
        store.register(name, field)
        store.write(name, field, tokenizer.encode(value, add_special_tokens=False), correction=False)
    if snapshot(store,tokenizer) != list(original):
        raise ValueError('A seed value failed to read back')
    queue = OpenVocabularyOffers(store)
    reference, pending = list(original), [None]*len(scopes)
    result = []
    counts = Counter()
    if fixed_decisions is not None and len(fixed_decisions) != len(steps):
        raise ValueError('The recorded action sequence must cover every turn')
    for turn, step in enumerate(steps, start=1):
        before = snapshot(store, tokenizer)
        by_scope = {scope:index for index,scope in enumerate(scopes)}
        active = {by_scope[option.name,option.field]:option for option in queue.open_options(turn=turn)}
        actual_pending = [tokenizer.decode(active[i].tokens,skip_special_tokens=True) if i in active else None
                          for i in range(len(scopes))]
        if fixed_decisions is not None:
            decision = tuple(fixed_decisions[turn - 1])
        elif policy is None:
            decision = step.intended
        else:
            sentence = torch.stack([hidden[encoding_text(step.text,name,i)] for i,(name,_) in enumerate(scopes)])
            state = torch.stack([state_features(step.text,scopes,words,before,actual_pending,i)
                                 for i in range(len(scopes))])
            head, cutoff = policy
            decision = tuple(choose(head, sentence, state, cutoff).tolist())
        if decision_hook is not None:
            decision = tuple(decision_hook(step, scopes, words, before, actual_pending, decision))
        before_reference = list(reference)
        reference_step(step, reference, pending)
        events_before = len(store.state.owners)
        outcomes = [actual_transition(queue, tokenizer, step, scopes, words, before, active, i, action, turn,
                                      require_presentation=require_presentation, confirmation_guard=confirmation_guard)
                    for i, action in enumerate(decision)]
        observed = snapshot(store,tokenizer)
        active_after = {by_scope[option.name,option.field]:option for option in queue.open_options(turn=turn)}
        after_pending = [tokenizer.decode(active_after[i].tokens,skip_special_tokens=True) if i in active_after else None
                         for i in range(len(scopes))]
        gold_scopes = {i for i,(old,new) in enumerate(zip(before_reference,reference,strict=True)) if old!=new}
        written = {i for i,status in enumerate(outcomes) if status=='committed'}
        counts['turns'] += 1
        counts['confirmed_targets'] += len(gold_scopes)
        counts['correct_confirmations'] += sum(i in written and observed[i]==reference[i] for i in gold_scopes)
        counts['no_write_turns'] += not gold_scopes
        counts['no_write_kept'] += not gold_scopes and len(store.state.owners)==events_before
        counts['unexpected_commits'] += len(written-gold_scopes)
        counts['current_exact'] += observed==reference
        counts['pending_exact'] += after_pending==pending
        counts['decision_exact'] += tuple(decision)==step.intended
        result.append({'text':step.text, 'phase': list(step.intended), 'decisions':list(decision), 'outcomes':outcomes,
                       'before':before,'observed':observed,'expected':list(reference),
                       'pending':after_pending,'expected_pending':list(pending)})
        if require_presentation:
            result[-1]['presentation'] = present_conflicting_reference(
                queue, tokenizer, step, scopes, words, observed, active_after, turn
            )
    old, end = digest(path), snapshot(store,tokenizer)
    reopened = JournalOpenVocabularyStore(path,organism,vocabulary,binding,CODEC_SEED).reload()
    if snapshot(reopened,tokenizer)!=end or digest(path)!=old or reopened.digests != store.digests:
        raise ValueError('Reopening changed the journal or its current readings')
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as connection:
        integrity=connection.execute('PRAGMA integrity_check').fetchone()[0]
    restored_history = []
    for event, key in enumerate(reopened.state.owners):
        recovered = read_tokens(reopened.state,reopened.vocab,key,event)
        if recovered is None:
            raise ValueError('A committed history event failed reconstruction')
        restored_history.append([key,tokenizer.decode(recovered,skip_special_tokens=True)])
    expected_history = [[0,original[0]],[1,original[1]]]
    for row in result:
        expected_history.extend([i,row['observed'][i]] for i,s in enumerate(row['outcomes']) if s=='committed')
    if restored_history!=expected_history or integrity!='ok':
        raise ValueError('Committed history or SQLite integrity differs')
    return counts,result,{'history':restored_history,'integrity':integrity,'sha256':old}


def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    sources={path:digest(path) for path in (
        Path(__file__), Path('spora/research_open_vocab_offers.py'), Path('spora/research_open_vocab_journal.py'),
        Path('spora/research_open_vocab_history.py'), Path('spora/research_pending_offers.py'),
        args.checkpoint,args.layer22/'attention.pt',args.layer22/'comparison.json',*(MODEL/name for name in FILES),
    )}
    tokenizer,base,model,runtime,identity,layers=load_frozen_study(args.checkpoint,args.layer22,sources,())
    groups={split:list(episodes(split)) for split in ROSTERS}
    values=[{value for entry in ROSTERS[split] for value in entry} for split in ROSTERS]
    if any(a & b for i,a in enumerate(values) for b in values[i+1:]):
        raise ValueError('Train/calibration/held identity or value overlap')
    texts=list(dict.fromkeys(encoding_text(step.text,name,i)
               for cases in groups.values() for scopes,_,_,steps in cases
               for step in steps for i,(name,_) in enumerate(scopes)))
    extractor=FrozenTurnFeatures(model,tokenizer,depth=23,single_sequence=True)
    with using(layers,'recurrent'):
        features=extractor(texts)
    hidden={text:torch.cat((features[i,:len(text)].float().mean(0),features[i,len(text)-1].float()))
            for i,text in enumerate(texts)}
    train=training_rows(groups['train'],hidden)
    *dev,expected=training_rows(groups['dev'],hidden)
    heads={name:TransitionHead(base.config.hidden_size,stateful)
           for name,stateful in (('language_only',False),('with_state',True))}
    trace={name:fit(head,train) for name,head in heads.items()}
    cutoff={}
    with torch.inference_mode():
        for name,head in heads.items():
            head.eval().requires_grad_(False)
            cutoff[name]=max((.4,.55,.65,.75,.85,.95), key=lambda t:(*merit(choose(head,*dev,t),expected),t))
    weight_file=args.output/'lifecycle.pt'
    atomic_save({'weights':{name:head.state_dict() for name,head in heads.items()},'cutoffs':cutoff,
                 'individual_sha256':identity,'sources':{str(p):h for p,h in sources.items()}},weight_file)
    saved=torch.load(weight_file,weights_only=True,map_location='cpu')
    for name,head in heads.items():
        head.load_state_dict(saved['weights'][name],strict=True)
    print('fit',len(texts),cutoff,flush=True)

    vocabulary=AlignedVocabulary(base.get_output_embeddings().weight.detach().cpu(),
                                 runtime.organism.config.memory_width,CODEC_SEED,tokenizer.eos_token_id)
    binding={'policy':digest(weight_file),'identity':identity}
    arms={}
    with torch.inference_mode():
        for kind in ('oracle','language_only','with_state'):
            policy=None if kind=='oracle' else (heads[kind],cutoff[kind])
            totals, results = Counter(), []
            for index,case in enumerate(groups['held']):
                path=(args.output/f'{kind}-{index}.sqlite3').resolve()
                scores,turns,journal=replay_episode(case,hidden,policy,tokenizer,path,runtime.organism,vocabulary,binding)
                totals.update(scores)
                results.append({'turns':turns,'journal':journal})
            if kind=='oracle' and (totals['current_exact']!=totals['turns'] or totals['pending_exact']!=totals['turns']):
                raise ValueError('Routing with known decisions failed to replay the reference')
            arms[kind]={'counts':totals,'episodes':results}
            print(kind,dict(totals),flush=True)
    if frozen_digest(runtime.organism,runtime.state)!=identity or any(digest(p)!=h for p,h in sources.items()):
        raise ValueError('A frozen input or the original individual changed')
    store_json(args.output/'result.json', {'arms':arms,'cutoffs':cutoff,'trace':trace,'weights_sha256':digest(weight_file),
               'individual_sha256':identity,'sources':{str(p):h for p,h in sources.items()},
               'seconds':perf_counter()-started,'peak_cuda_bytes':torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint','layer22','output'):
        parser.add_argument(argument,type=Path)
    main(parser.parse_args())
