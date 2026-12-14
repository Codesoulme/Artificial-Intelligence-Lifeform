"""Build a replayable synthetic feedback stream and freeze its four role readouts."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_owner_removal as previous
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora import research_owner_learning as learning
from spora.research_revision_ledger import verify_ledger_segments, write_ledger_segment
from spora.language_training import atomic_save
import torch
from torch.nn import functional as F


study, dev = previous.study, previous.study.dev
ARMS = ('parent','nearest','local','refit')
DEV = ROOT/'runs/research/spora-owner-learning-v1-20261214'


def inputs():
    return dict(prior=previous.PIN, script=file_sha256(__file__), module=file_sha256(learning.__file__),
                bank=file_sha256(ROOT/'spora/research_relation_chain.py'),
                weight=file_sha256(ROOT/'spora/research_ttt_ntp.py'), sources=study.inputs())


def sources():
    path = previous.SOURCE
    result, manifest = read(path/'result.json'), read(path/'manifest.json')
    if (file_sha256(path/'result.json') != previous.PIN or manifest['inputs'] != study.inputs()
            or file_sha256(path/'manifest.json') != result['manifest']
            or file_sha256(path/'features.pt') != manifest['features']):
        raise ValueError('Changed feedback source')
    base, _ = study.setup()
    return base, dev.study.dated.audit.load(path/'features.pt')


def observations(cases):
    for _,field,names,text,gold,_ in list(study.scenes(cases))[::4]:
        for part,target in zip(study.owner.split(text,names),gold,strict=True):
            if part.masked:
                yield field, text[part.start:part.stop], part, target


def segment(book, root, segments):
    args = {}
    if segments:
        last = segments[-1]
        args = dict(start_version=last['end_version']+1, initial_parent_hash=last['head_hash'],
                    initial_parent_event_id=last['last_event_id'])
    remaining = book.ledger.ledger_events[args.get('start_version',0):]
    segments.append(write_ledger_segment(root,remaining,**args))


def build(root):
    sources()
    root.mkdir(exist_ok=False)
    book, segments = learning.OwnerReviews(), []
    groups = read(study.DATA)
    for g in ('alpha','beta'):
        for i,(field,text,part,_) in enumerate(observations(groups[g])):
            book.submit(f'{g}:{i}','2025-08-02','observe',source='user_statement',statement=text,
                        mentions=list(part.people),field=field,effective='2025-08-01')
    segment(book,root,segments)
    for g,day in [('alpha','2025-08-03'),('beta','2025-08-04')]:
        for i,(*_,target) in enumerate(observations(groups[g])):
            book.submit(f'{g}:{i}:ok',day,'confirm',target=f'{g}:{i}',source='user_confirmation',person=target)
        segment(book,root,segments)
    for g,day in [('alpha','2025-08-05'),('beta','2025-08-06')]:
        for i,_ in enumerate(observations(groups[g])):
            book.submit(f'{g}:{i}:undo',day,'revoke',target=f'{g}:{i}',source='user_undo',previous=f'{g}:{i}:ok')
        segment(book,root,segments)
    save(root/'manifest.json',dict(inputs=inputs(),segments=segments,synthetic=True,publishable=False))


class Readers:
    def __init__(self,base,words,support):
        samples = [(base['features'][t],i) for i,g in enumerate(dev.HEADERS) for t in g]
        anchors = torch.stack([x for x,_ in samples])
        self.local = learning.LocalRoles(base['candidate'],anchors,words,support)
        samples.extend((words[t],v[0]) for t,v in support.items())
        x = torch.stack([v for v,_ in samples])
        y = F.one_hot(torch.tensor([i for _,i in samples]),3).float()
        self.refit = x.T @ torch.linalg.solve(x @ x.T + .001*torch.eye(len(x)),y)

    def read(self, vector):
        row = self.local.read(vector)
        row['refit'] = int((vector @ self.refit).argmax())
        return row

    def tensors(self):
        state = dict(refit=self.refit)
        if self.local.bank is not None:
            state.update(keys=self.local.bank.keys,values=self.local.bank.values)
        return state


def summary(pairs, readers):
    rows = [(readers.read(x), y) for x,y in pairs]
    return {arm:dict(correct=sum(r[arm]==y for r,y in rows),
                     wrong_owner=sum(r[arm]!=y and r[arm]!=2 for r,y in rows),
                     lost=sum(r[arm]!=y and r['parent']==y for r,y in rows),
                     gained=sum(r[arm]==y and r['parent']!=y for r,y in rows)) for arm in ARMS}


def restore(root, base, words):
    manifest = read(root/'manifest.json')
    if manifest['inputs'] != inputs():
        raise ValueError('Feedback protocol changed')
    segments = manifest['segments']
    events = verify_ledger_segments(segments,root)['events']
    book = learning.OwnerReviews.replay(events)
    states = {}
    for day,count in [(2,0),(3,12),(4,24),(5,12),(6,0)]:
        prefix = learning.OwnerReviews.replay(events[:segments[day-2]['end_version']+1])
        support = book.support(known_by=f'2025-08-0{day}')
        if len(support) != count or support != prefix.support():
            raise ValueError('Support mismatch after replay')
        states[day] = Readers(base,words,support)
    if not torch.equal(states[6].refit,base['candidate']) or states[6].local.bank is not None:
        raise ValueError('Full rollback drift')
    independent = Readers(base,words,{t:y for t,y in book.support(known_by='2025-08-04').items()
                                      if y[1][0].startswith('beta:')})
    if any(not torch.equal(v,states[5].tensors()[k]) for k,v in independent.tensors().items()):
        raise ValueError('Partial rollback drift')
    return states


def verify(root):
    base, words = sources()
    states = restore(root,base,words)
    anchors = [(base['features'][t],i) for i,g in enumerate(dev.HEADERS) for t in g]
    groups = {g:[(words[p.masked],p.people.index(who)) for _,_,p,who in observations(cases)]
              for g,cases in read(study.DATA).items()}
    groups['anchors'] = anchors
    scores = {}
    for day, readers in states.items():
        scores[day] = {g:summary(pairs,readers) for g,pairs in groups.items()}
        if scores[day]['anchors']['local']['lost']:
            raise ValueError('Protected role drift')
    if scores[2]!=scores[6]:
        raise ValueError('Prediction rollback drift')
    fitted = states[4]
    leak = float(fitted.local.bank.read(fitted.local.anchors).abs().max())
    if leak > 1e-4:
        raise ValueError('Projection drift')
    atomic_save(fitted.tensors(),root/'weights.pt')
    save(root/'result.json',dict(manifest=file_sha256(root/'manifest.json'),weights=file_sha256(root/'weights.pt'),
         scores=scores,max_anchor_residual=leak,synthetic=True,publishable=False))
    print('alpha to beta',scores[3]['beta'],'beta to alpha',scores[5]['alpha'],'protected',leak)
    print('reviewed',scores[4])


if __name__ == '__main__':
    torch.set_num_threads(2)
    {'build':build,'verify':verify}[sys.argv[2]](Path(sys.argv[1]).resolve())
