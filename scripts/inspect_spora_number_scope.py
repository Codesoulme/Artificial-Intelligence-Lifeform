"""Read-only scope diagnostic. Never apply the retrospective threshold to generation."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_transfer as run

torch, audit = run.torch, run.audit


def coverage(reference, objects, queries):
    if (reference.ndim!=2 or queries.ndim!=2 or reference.shape[1]!=queries.shape[1]
            or len(objects)!=len(reference) or len(set(objects))<2
            or any(not torch.allclose(x.norm(dim=-1),x.new_ones(len(x)),atol=1e-5)
                   for x in (reference,queries))):
        raise ValueError('Expected normalized features from distinct objects')
    same = torch.tensor([[a==b for b in objects] for a in objects],device=reference.device)
    # Exclude all three variations of the same object, not just the query itself.
    cross = (reference @ reference.T).masked_fill(same,-torch.inf).amax(1)
    floor = cross.min()
    similarities = (queries @ reference.T).amax(1)
    return float(floor),similarities.tolist(),(similarities>=floor).tolist()


def inspect(root,pin,answers):
    obj = audit.pinned_json(root/'result.json',pin)
    previous = audit.pinned_json(run.SOURCE/'result.json',run.PIN)
    if (obj['bindings']['previous']!=run.PIN or audit.sha(root/'state.pt')!=obj['state']
            or audit.sha(run.SOURCE/'state.pt')!=previous['state']):
        raise ValueError('Changed features')
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL,local_files_only=True,trust_remote_code=False)
    states,reader = run.restore(tok)
    state = torch.load(root/'state.pt',map_location='cpu',weights_only=True)
    decisions,arms = run.routes(states,reader,state)
    if (run.bindings(run.plan(tok,states))!=obj['bindings'] or decisions!=obj['decisions']
            or not torch.equal(arms['learned'][0],state['active'])
            or run.summary(tok,arms,obj['outputs'])!=obj['summary']):
        raise ValueError('Changed transfer experiment')
    old = torch.load(run.SOURCE/'state.pt',map_location='cpu',weights_only=True)['vectors']
    rows = run.study.cases()
    train = [i for i,r in enumerate(rows) if r['group'] in ('anchor','alpha','beta')]
    held = [i for i,r in enumerate(rows) if r['group'] in ('first','second')]
    fresh = run.cases()
    queries = torch.cat((old[held],state['features']))
    floor,scores,passed = coverage(old[train],[rows[i]['name'] for i in train],queries)
    print('training floor',floor,'prior coverage',sum(passed[:len(held)]),'/',len(held))
    for label in (0,1,2,None):
        group = [i for i,r in enumerate(fresh) if r['label']==label]
        active = [i for i in group if decisions[i]['local']!=1]
        accepted = [i for i in group if passed[len(held)+i]]
        print('label',label,'in scope',accepted,'active',active,'both',sorted(set(active)&set(accepted)))
    for i,row in enumerate(fresh):
        print(i,round(scores[len(held)+i],5),decisions[i]['parent'],decisions[i]['local'],row['question'])
        if answers:
            for name in ('parent','learned','swapped'):
                tokens = obj['outputs'][name][i]
                if name!='parent' and tokens==obj['outputs']['parent'][i]:
                    print(name,'unchanged')
                    continue
                parsed = run.receipt.split_output(tok,tokens,True)
                print(name,parsed['status'],parsed['ended'],' '.join(parsed['answer'].split()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('pin')
    cli.add_argument('--answers',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(2)
    inspect(args.root,args.pin,args.answers)
