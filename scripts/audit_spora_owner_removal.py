"""Post-hoc: does removing a second person's statement expose a hidden cross-person write?"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_evidence_owner as study
from scripts.run_spora_revision_pairs import file_sha256, read, save
from spora.research_bitemporal_repair import RepairBook
from spora.research_revision_ledger import write_ledger_segment, verify_ledger_segments


SOURCE = ROOT / 'runs/research/spora-owner-swap-v1-20261214'
PIN = 'fd24b5da33d2aa128916d77aea1ae6d7ec1997b8966ffc58f9b205d4b4e3a982'


def run(root):
    result = read(SOURCE/'result.json')
    manifest = read(SOURCE/'manifest.json')
    if (file_sha256(SOURCE/'result.json') != PIN or manifest['inputs'] != study.inputs()
            or file_sha256(SOURCE/'manifest.json') != result['manifest']
            or file_sha256(SOURCE/'features.pt') != manifest['features']
            or file_sha256(SOURCE/'details.json') != result['details']):
        raise ValueError('Unknown source')
    words = study.dev.study.dated.audit.load(SOURCE/'features.pt')
    head, _ = study.setup()
    def role(text):
        return int((words[text] @ head['candidate']).argmax())
    def compare(key, a, b):
        return study.dev.classify(head['event'],words[b])
    root.mkdir(exist_ok=False)
    summary = {}
    for group,cases in read(study.DATA).items():
        full = read(SOURCE/'details.json')[group]['candidate']
        log, rows = RepairBook(compare), []
        for j, (_,field,people,*_) in enumerate(study.scenes(cases)):
            if j % 2:
                continue
            for k in range(2):
                for name in people:
                    entity = f'{j}:{k}:{name}'
                    log.submit(entity+':old',entity,field,str(study.D1),action='report',source='user_statement',
                               effective='2025-07-01',value='prior')
        for j, (i,field,people,text,gold,labels) in enumerate(study.scenes(cases)):
            if j % 2:
                continue  # After removing the other clause, the order reversal only duplicates the example.
            parts = study.owner.split(text,people)
            for k,part in enumerate(parts):
                only = text[part.start:part.stop]
                note = study.Note(('session',field,'doc','revision'),study.D1,study.D2,only)
                hits = [n for n in people if study.owner.current_evidence([note],people,n,as_of=study.D1,
                                                                          known_by=study.D2,role=role)]
                if len(hits)>1:
                    raise ValueError('Multiple assignments')
                target = hits[0] if hits else None
                changed = False
                if target is not None:
                    # Different simulated worlds must not leak into each other's histories.
                    entity = f'{j}:{k}:{target}'
                    log.submit(entity+':new',entity,field,str(study.D2),action='report',source='user_statement',
                               effective=str(study.D1),value=part.body)
                    changed = len(log.history(entity,field)) == 2
                for name in people:
                    key = f'{j}:{k}:{name}'
                    if (len(log.history(key,field,known_by=str(study.D1))) != 1
                            or (name != target and len(log.view(key,field)) != 1)):
                        raise ValueError('Unrelated or prior history changed')
                prior = full[j]['answers'][people.index(target)] if target else None
                rows.append(dict(case=i, position=k, truth=gold[k], assigned=target, label=labels[k],
                                 changed=changed, newly_wrong=changed and target!=gold[k] and prior['signal']!='change'))
        segment = write_ledger_segment(root/group,log.ledger.ledger_events)
        events = verify_ledger_segments([segment],root/group)['events']
        replay = RepairBook.replay(events,compare,mode='full')
        if replay.ledger.ledger_event_count != len(events):
            raise ValueError('Incomplete replay')
        counts = dict(total=len(rows), correct_owner=sum(r['assigned']==r['truth'] for r in rows),
                      wrong_owner=sum(r['assigned'] not in (None,r['truth']) for r in rows),
                      wrongly_changed=sum(r['changed'] and r['assigned']!=r['truth'] for r in rows),
                      newly_wrong=sum(r['newly_wrong'] for r in rows),
                      valid_change=sum(r['changed'] and r['assigned']==r['truth'] and r['label']=='change' for r in rows))
        print(group,counts)
        summary[group]=dict(counts=counts,rows=rows,segment=segment)
    save(root/'result.json',dict(parent=PIN,script=file_sha256(__file__),summary=summary,
         synthetic=True,diagnostic_only=True,publishable=False))


if __name__ == '__main__':
    study.torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
