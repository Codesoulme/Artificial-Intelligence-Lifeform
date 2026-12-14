"""Freeze the role decoder independently of the already reviewed event readout."""

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_context_evidence as study
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora import research_evidence_owner as owner
from spora import research_context_evidence as probe
from spora.language_training import atomic_save
import torch
from torch.nn import functional as F


PRIOR = ROOT / 'runs/research/spora-context-cross-v1-20261214'
PIN = 'c6ae5b65e4e1e0e3253fb974448ac0fb00206808e124aa2cf01e79347d814f3b'
LAYER = 14
HEADERS = (
    ('甲对乙说起自己的经历', '甲告诉乙自己的情况', '甲向乙介绍自己的近况', '甲在乙面前谈起自己',
     '甲给乙看了自己的记录', '甲作为乙的同事回忆自己的情况',
     '甲和乙当中前者的情况', '甲与乙两人里第一位的档案', '甲由乙代为登记', '甲请乙替自己填写'),
    ('甲说起乙的经历', '甲讲述了乙的情况', '甲介绍乙的近况', '甲在会上谈到乙',
     '甲给我看了乙的记录', '甲替乙填写个人情况', '甲和乙当中后者的情况',
     '甲与乙两人里第二位的档案', '甲代乙登记', '甲帮乙整理材料'),
    ('甲和乙有一人的经历', '甲乙两人的材料混了', '甲或乙的情况', '不清楚是甲还是乙',
     '甲与乙中某人的近况', '甲和乙的表没署名', '甲乙两份记录无法区分',
     '甲与乙当中有一位', '甲乙都在场但不知指谁', '以下内容无法确定属于甲还是乙'),
)


def inputs():
    if file_sha256(PRIOR / 'result.json') != PIN:
        raise ValueError('Wrong evidence parent')
    parent = read(PRIOR / 'result.json')
    if file_sha256(PRIOR / 'states.pt') != parent['states'] or parent['layer'] != LAYER:
        raise ValueError('Wrong evidence states')
    paths = dict(script=__file__, owner=owner.__file__, probe=probe.__file__, development=study.DEV,
                 regression=study.TEST, clauses=ROOT/'spora/research_clause_actions.py',
                 timeline=ROOT/'spora/research_version_timeline.py', source=study.source.__file__)
    return dict(parent=PIN, files={k:file_sha256(v) for k,v in paths.items()})


@torch.inference_mode()
def feature(chat, text):
    ids = chat.tokenizer.encode(text, return_tensors='pt', add_special_tokens=False).to(chat.base.device)
    h = chat.base.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states[LAYER][0]
    return F.normalize(h.float().mean(0), dim=0).cpu()


def events():
    saved = study.dated.audit.load(PRIOR/'states.pt')['middle']
    samples = [(saved[t], y) for *_, notes in read(study.DEV)['development'] for y,t in notes.items()]
    head = probe.fit(torch.stack([x for x,_ in samples]), [y for _,y in samples])
    original = read(PRIOR/'result.json')['details']
    for group, rows in read(study.TEST).items():
        decisions = [{y:classify(head['weight'], saved[t]) for y,t in notes.items()} for *_,notes in rows]
        if decisions != original[group]['controls']['middle']:
            raise ValueError('Event readout no longer reproduces the prior predictions')
    return head['weight']


def classify(weight, vector):
    return probe.LABELS[(vector @ weight).argmax()]


def train(features):
    train = [(features[t], idx) for idx,group in enumerate(HEADERS) for t in group]
    return owner.fit_roles(torch.stack([x for x,_ in train]), [idx for _,idx in train])


def run(root):
    start = time.perf_counter()
    binding = inputs()
    event = events()
    study.source.suite.verify()
    root.mkdir(exist_ok=False)
    profile, chat = study.source.isolate(root)
    features = {t:feature(chat,t) for group in HEADERS for t in group}
    role = train(features)
    train_right = sum(int((features[t] @ role).argmax()) == i for i,g in enumerate(HEADERS) for t in g)
    study.source.check_isolation(profile, chat)
    if binding != inputs():
        raise ValueError('Development sources changed')
    atomic_save(dict(role=role, event=event, features=features),root/'heads.pt')
    save(root/'result.json', dict(inputs=binding, model=file_sha256(root/'heads.pt'), train_right=train_right,
         train_count=len(features), regression_predictions=48, seconds=time.perf_counter()-start,
         peak=torch.cuda.max_memory_allocated(), synthetic=True, publishable=False))
    print('role training',train_right,'/',len(features),'previous event predictions reproduced',48)


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
