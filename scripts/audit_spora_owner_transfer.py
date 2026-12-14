"""Diagnostic ablation: transfer one reviewed batch, counting each utterance only once."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_owner_removal as removal
from scripts.run_spora_revision_pairs import file_sha256, read, save
from spora import research_context_evidence as probe
import torch
from torch.nn import functional as F


study, dev = removal.study, removal.study.dev


def supports(cases, words):
    roles, events = [], []
    for _,_,people,text,gold,labels in list(study.scenes(cases))[::4]:
        for p,n,y in zip(study.owner.split(text,people),gold,labels,strict=True):
            if p.masked:
                roles.append((words[p.masked],p.people.index(n)))
            events.append((words[p.body],y))
    return roles,events


def fit(base, original, support):
    roles = [(base['features'][t],i) for i,g in enumerate(dev.HEADERS) for t in g] + support[0]
    x = torch.stack([v for v,_ in roles])
    y = F.one_hot(torch.tensor([n for _,n in roles]),3).float()
    role = x.T @ torch.linalg.solve(x @ x.T + .001 * torch.eye(len(x)), y)
    events = [(original[t],k) for *_,notes in read(dev.study.DEV)['development'] for k,t in notes.items()]
    events.extend(support[1])
    event = probe.fit(torch.stack([v for v,_ in events]),[k for _,k in events])['weight']
    return dict(candidate=role,event=event)


def regress(original, weight):
    old = read(dev.PRIOR/'result.json')['details']
    transitions = []
    for g, cases in read(dev.study.TEST).items():
        for (*_,notes),prior in zip(cases,old[g]['controls']['middle'],strict=True):
            for k,t in notes.items():
                transitions.append((prior[k]==k,dev.classify(weight,original[t])==k))
    return dict(correct=sum(b for _,b in transitions),gained=sum(not a and b for a,b in transitions),
                lost=sum(a and not b for a,b in transitions))


def run(root):
    src = removal.SOURCE
    manifest = read(src/'manifest.json')
    prior = read(src/'result.json')
    if (file_sha256(src/'result.json') != removal.PIN or file_sha256(src/'manifest.json') != prior['manifest']
            or manifest['inputs'] != study.inputs() or file_sha256(src/'features.pt') != manifest['features']):
        raise ValueError('Source changed')
    base,_ = study.setup()
    original = dev.study.dated.audit.load(dev.PRIOR/'states.pt')['middle']
    words = dev.study.dated.audit.load(src/'features.pt')
    groups = read(study.DATA)
    results = {}
    for train,test in [('alpha','beta'),('beta','alpha')]:
        sup = supports(groups[train],words)
        results[train] = {}
        for mode,subset in [('baseline',([],[])),('roles',(sup[0],[])),('events',([],sup[1])),('both',sup)]:
            updated = fit(base, original, subset)
            scores,detail = study.assess(groups[test],words,{**base,**updated})
            if mode=='baseline' and scores['candidate'] != prior['scores'][test]['candidate']:
                raise ValueError('Did not reproduce prior experiment')
            role_wrong, role_missing = 0,0
            for row in detail['candidate'][::4]:
                for n,g in zip(row['assigned'],row['gold'],strict=True):
                    role_wrong += n is not None and n != g
                    role_missing += n is None
            results[train][mode] = dict(test=test,training_counts=list(map(len,subset)),
                metrics=scores['candidate'], wrong_per_16=role_wrong, unresolved_per_16=role_missing,
                old_events=regress(original,updated['event']))
            s = results[train][mode]
            print(train,mode,[s['metrics'][k] for k in ('owner','evidence','grounded','full','wrong_person_write','missed')],
                  role_wrong,role_missing,s['old_events'])
        if any(not torch.equal(v,base[k]) for k,v in fit(base,original,([],[])).items()):
            raise ValueError('Restoring development support did not reproduce both weights')
    root.mkdir(exist_ok=False)
    save(root/'result.json',dict(parent=removal.PIN,script=file_sha256(__file__),results=results,
         exact_refit=True,synthetic=True,diagnostic_only=True,publishable=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
