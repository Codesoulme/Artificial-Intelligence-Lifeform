"""Frozen comparison on unseen attributions, both alone and with a second statement."""

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_owner_learning as audit
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora.research_bitemporal_repair import RepairBook
from spora.language_training import atomic_save
from spora.research_revision_ledger import verify_ledger_segments, write_ledger_segment
import torch


PIN = 'e86eaf42908ab8c9be5d5213f3fead9cd5a06c8d498328c56d5751752f7a7337'
DATA = ROOT/'data/spora-owner-generalization-v1.json'
dev,study = audit.dev,audit.study


def setup():
    base, words = audit.sources()
    result = read(audit.DEV/'result.json')
    if (file_sha256(audit.DEV/'result.json') != PIN or file_sha256(audit.DEV/'manifest.json') != result['manifest']
            or file_sha256(audit.DEV/'weights.pt') != result['weights']):
        raise ValueError('Changed development model')
    readers = audit.restore(audit.DEV,base,words)[4]
    frozen = dev.study.dated.audit.load(audit.DEV/'weights.pt')
    if any(not torch.equal(frozen[k],v) for k,v in readers.tensors().items()):
        raise ValueError('Feedback reconstruction drift')
    return base,words,readers


def inputs():
    return dict(parent=PIN,script=file_sha256(__file__),data=file_sha256(DATA),protocol=audit.inputs(),
                projection=file_sha256(ROOT/'spora/research_bitemporal_repair.py'))


def examples(rows):
    for i,(field,names,clauses) in enumerate(rows):
        for swap in (False,True):
            a,b = names[::-1] if swap else names
            text = ''.join(frame.format(a,b)+'：'+body for frame,body,_,_ in clauses)
            parts = study.owner.split(text,names)
            if len(parts) != len(clauses):
                raise ValueError('Statement segmentation changed')
            gold = tuple((a,b,None)[idx] for _,_,idx,_ in clauses)
            yield i,swap,field,names,parts,gold,tuple(c[-1] for c in clauses)


def validate(data,known):
    if set(data) != {'first','second'}:
        raise ValueError('Need two batches')
    used = set(known) | {t for g in dev.HEADERS for t in g}
    people = {n for rows in read(study.DATA).values() for _,names,*_ in rows for n in names}
    for row in [*read(dev.study.DEV)['development'],*(c for group in read(dev.study.TEST).values() for c in group)]:
        people.add(row[0])
        used.update(row[-1].values())
    for rows in data.values():
        if len(rows)!=8 or any(sum(row[0]==f for row in rows)!=4 for f in ('occupation','residence')):
            raise ValueError('Unbalanced stories')
        for i,swap,_,names,parts,gold,labels in examples(rows):
            if swap:
                continue
            if (len(names)!=2 or people.intersection(names) or (i<6 and set(gold)!=set(names))
                    or (i>=6 and gold!=(None,)) or any(k not in study.LABELS for k in labels)):
                raise ValueError('Bad participants or contrast')
            people.update(names)
            for p in parts:
                if not p.masked or p.masked in used or p.body in used or any(n in p.body for n in names):
                    raise ValueError(f'Repeated or invalid input {p.masked}')
                used.update((p.masked,p.body))


def encode(root,data,binding):
    start = time.perf_counter()
    dev.study.source.suite.verify()
    root.mkdir(exist_ok=False)
    profile,chat = dev.study.source.isolate(root)
    words = {}
    for rows in data.values():
        for _,_,_,_,parts,_,_ in examples(rows):
            for p in parts:
                for text in (p.masked,p.body):
                    if text not in words:
                        words[text] = dev.feature(chat,text)
    dev.study.source.check_isolation(profile,chat)
    if inputs()!=binding:
        raise ValueError('Changed experiment inputs')
    atomic_save(words,root/'features.pt')
    save(root/'features.json',dict(inputs=binding,features=file_sha256(root/'features.pt'),
         seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated(),synthetic=True,publishable=False))
    print('unique inputs',len(words))


def trials(rows,words,readers,arm):
    for i,swap,field,names,parts,gold,labels in examples(rows):
        decisions = [readers.read(words[p.masked])[arm] for p in parts]
        directory = {n:[n] for n in names}
        def resolve(index,registry):
            return audit.learning.enrolled_owner(parts[index],decisions[index],registry)
        for j,part in enumerate(parts):
            common = dict(story=i,swap=swap,field=field,names=names,body=part.body,frame=part.masked,
                          gold=gold[j],label=labels[j],clause=j)
            chosen = resolve(j,directory)
            if gold[j] is None:
                yield dict(common,kind='ambiguous',chosen=chosen)
                continue
            yield dict(common,kind='alone',chosen=chosen)
            # Both clauses mention both people. As in the prior reader, unresolved or
            # duplicate assignments prevent a unique evidence selection in this view.
            other = resolve(1-j,directory)
            yield dict(common,kind='together',chosen=chosen if other and other!=chosen else None)
            for kind,keys in [('stranger',[]),('homonym',['left','right'])]:
                yield dict(common,kind=kind,chosen=resolve(j,{**directory,gold[j]:keys}))


def simulate(root,rows,words,readers,base,arm):
    def scorer(key,a,b):
        return dev.classify(base['event'],words[b])
    cases = list(trials(rows,words,readers,arm))
    book = RepairBook(scorer)
    # Isolate counterfactual scenes, but put both clauses of the joint view in the same world.
    worlds, accounts = {}, {}
    for c in cases:
        world = (c['story'],c['swap'],c['kind'],None if c['kind']=='together' else c['clause'])
        c['world'] = worlds.setdefault(world,len(worlds))
        registered = list(c['names'])
        if c['kind'] in ('homonym','stranger'):
            registered.remove(c['gold'])
        if c['kind']=='homonym':
            registered.extend(('left','right'))
        accounts[world] = registered
    for w,idx in worlds.items():
        field = rows[w[0]][0]
        for name in accounts[w]:
            entity = f'{idx}:{name}'
            book.submit(entity+':old',entity,field,'2025-09-01',action='report',source='user_statement',
                        effective='2025-08-01',value='prior')
    writes = set()
    for c in cases:
        chosen = c['chosen']
        c['signal'] = 'uncertain'
        if chosen is not None:
            entity = f"{c['world']}:{chosen}"
            book.submit(entity+':notice',entity,c['field'],'2025-09-03',action='report',source='user_statement',
                        effective='2025-09-02',value=c['body'])
            c['signal'] = book.view(entity,c['field'])[-1].signal
            if c['signal']=='change':
                writes.add(entity)
    segment = write_ledger_segment(root,book.ledger.ledger_events)
    restored = RepairBook.replay(verify_ledger_segments([segment],root)['events'],scorer,mode='full')
    for w,idx in worlds.items():
        field = rows[w[0]][0]
        for name in accounts[w]:
            entity = f'{idx}:{name}'
            if (len(restored.history(entity,field,known_by='2025-09-02'))!=1
                    or len(restored.history(entity,field))!=1+int(entity in writes)):
                raise ValueError('History drift outside selected writes')
    return cases,segment


def summarize(cases):
    result = {}
    for kind in ('alone','together','stranger','homonym','ambiguous'):
        group = [c for c in cases if c['kind']==kind]
        known = kind in ('alone','together')
        def correct(c):
            if not known:
                return c['chosen'] is None
            return c['chosen']==c['gold'] and c['label']==c['signal']
        by_story = {c['story'] for c in group}
        result[kind] = dict(count=len(group), assigned=sum(c['chosen'] is not None for c in group),
            right_owner=sum(c['chosen']==c['gold'] and known for c in group),
            wrong_write=sum(c['signal']=='change' and (not known or c['gold']!=c['chosen']) for c in group),
            false_change=sum(c['signal']=='change' and c['label']!='change' for c in group),
            missed=sum(known and c['label']=='change' and not correct(c) for c in group),
            joint=sum(map(correct,group)),full=sum(all(correct(c) for c in group if c['story']==i) for i in by_story))
    return result


def run(root,stage):
    base,known,readers = setup()
    binding = inputs()
    data = read(DATA)
    validate(data,known)
    if stage=='encode':
        return encode(root,data,binding)
    meta = read(root/'features.json')
    if stage!='verify' or meta['inputs']!=binding or meta['features']!=file_sha256(root/'features.pt'):
        raise ValueError('Unknown features')
    words = dev.study.dated.audit.load(root/'features.pt')
    results,details = {},{}
    for group,rows in data.items():
        results[group],details[group] = {},{}
        for arm in audit.ARMS:
            cases,segment = simulate(root/group/arm,rows,words,readers,base,arm)
            stats = summarize(cases)
            results[group][arm] = dict(stats=stats,segment=segment)
            details[group][arm] = cases
            print(group,arm,[(k,v['right_owner'],v['wrong_write'],v['joint'],v['full']) for k,v in stats.items()])
    save(root/'details.json',details)
    save(root/'result.json',dict(results=results,details=file_sha256(root/'details.json'),
         manifest=file_sha256(root/'features.json'),synthetic=True,publishable=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
