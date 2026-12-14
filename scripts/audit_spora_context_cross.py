"""Post-hoc paired prompt switch and note-only controls on the reviewed evidence set."""

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_context_feedback as feedback
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora import research_context_evidence as probe
from spora.language_training import atomic_save
import torch
from torch.nn import functional as F


study = feedback.study
PIN = '94450683e8d6055169b04a2c93f3b9a02a63e6701a4d4362f8f7f3df051e69c4'


def grams(text):
    return set(text) | {text[i:i+2] for i in range(len(text)-1)}


def controls(examples, cases, features):
    train = [(t,k) for *_, notes in examples for k,t in notes.items()]
    vocab = sorted(set().union(*(grams(t) for t,_ in train)))
    def lexical(t):
        present = grams(t)
        return F.normalize(torch.tensor([float(k in present) for k in vocab]), dim=0)
    result = {}
    for kind, vector in [('characters', lexical), ('middle', features.__getitem__)]:
        head = probe.fit(torch.stack([vector(t) for t,_ in train]), [k for _,k in train])
        result[kind] = [{k:probe.predict(head, vector(t), torch.zeros(3))['learned'] for k,t in notes.items()}
                        for *_, notes in cases]
    return result


@torch.inference_mode()
def run(root):
    start = time.perf_counter()
    parent, dev = feedback.TEST, feedback.DEV
    if file_sha256(parent / 'result.json') != PIN or file_sha256(dev / 'result.json') != feedback.DEV_PIN:
        raise ValueError('Unexpected comparison source')
    manifest = read(parent / 'features.json')['inputs']
    result = read(parent / 'result.json')
    if (manifest['protocol'] != study.bind() or manifest['test'] != file_sha256(study.TEST)
            or file_sha256(parent/'features.json') != result['features']
            or file_sha256(parent/'predictions.json') != result['predictions']
            or file_sha256(dev/'head.pt') != result['head']):
        raise ValueError('Changed source')
    old = study.load(parent, manifest)
    head = study.dated.audit.load(dev/'head.pt')
    prior = read(parent/'predictions.json')
    development = read(study.DEV)['development']
    groups = read(study.TEST)
    root.mkdir(exist_ok=False)
    study.source.suite.verify()
    profile, chat = study.source.isolate(root)
    projection = chat.base.lm_head.weight[[chat.tokenizer.encode(c, add_special_tokens=False)[0]
                                           for c in 'ABC']].float().to(chat.base.device)
    mid = len(chat.base.model.layers) // 2
    features, crossed, summary, details = {}, {}, {}, {}
    for cases in [development, *groups.values()]:
        for *_, notes in cases:
            for t in sorted(notes.values()):
                ids = chat.tokenizer.encode(t, return_tensors='pt', add_special_tokens=False).to(chat.base.device)
                output = chat.base.model(input_ids=ids, output_hidden_states=True, use_cache=False)
                features[t] = F.normalize(output.hidden_states[mid][0].float().mean(0), dim=0).cpu()
    for group, cases in groups.items():
        original = int(group == 'beta')
        crossed[group] = []
        for i, (*scope, notes) in enumerate(cases):
            if i == 0:
                check = study.capture(chat, projection, scope, (), original)
                if any(not torch.allclose(a,b,atol=1e-6) for a,b in zip(check,old[group][i]['blank'])):
                    raise ValueError('Original blank changed')
            row = {'blank':study.capture(chat, projection, scope, (), 1-original)}
            for t in sorted(notes.values()):
                row[t] = study.capture(chat, projection, scope, (t,), 1-original)
            crossed[group].append(row)
        fixed = feedback.score(cases, old[group], head)
        if any(prior[group][k] != v for k,v in fixed.items()):
            raise ValueError('Original scores changed')
        changed = feedback.score(cases, crossed[group], head)
        changed['native'] = [{k:probe.LABELS[row[t][1].argmax()] for k,t in notes.items()}
                             for (*_,notes),row in zip(cases,crossed[group],strict=True)]
        stats = {}
        for arm, new in changed.items():
            by_style = {original:prior[group][arm], 1-original:new}
            stats[arm] = dict(style0=probe.metrics(by_style[0]), style1=probe.metrics(by_style[1]),
                              flips=sum(a[k]!=b[k] for a,b in zip(by_style[0],by_style[1]) for k in probe.LABELS))
        notes_only = controls(development, cases, features)
        stats.update({k:probe.metrics(v) for k,v in notes_only.items()})
        summary[group], details[group] = stats, dict(switched=changed, controls=notes_only)
        print(group, stats['learned'], stats['characters'], stats['middle'], flush=True)
    study.source.check_isolation(profile, chat)
    atomic_save(dict(middle=features, crossed=crossed),root/'states.pt')
    save(root/'result.json',dict(parent=PIN, script=file_sha256(__file__), feedback=file_sha256(feedback.__file__),
         states=file_sha256(root/'states.pt'), seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated(),
         summary=summary, details=details, layer=mid, diagnostic_only=True, synthetic=True, publishable=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
