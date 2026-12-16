"""One held-out polarity crossover with the previously sealed readout."""
import argparse
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from scripts import probe_spora_roster_references as prior

torch, save, sha, read = prior.torch, prior.save, prior.sha, prior.read
ROOT = prior.OLD.parent/'spora-roster-references-v1-20261216'
PIN = '29135144b99a88c83994d25ba8e592162788baf2dd7a469cfbf5523e6b0fbc6f'
FORMS = ('{task}由{yes}负责而非{no}', '{task}并非由{no}负责而是由{yes}负责')
REFS = (('甲', '乙'), ('前者', '后者'), ('名单第1位', '名单第2位'), ('名单第一位', '名单第二位'))


def cases():
    for task, words in product(('装订', '清点', '编目', '校样'), REFS):
        for i, frame in product(range(2), FORMS):
            yield frame.format(task=task, yes=words[i], no=words[1-i])


def metrics(predictions):
    if len(predictions) != 64:
        raise ValueError('Incomplete crossover')
    scores = {}
    for j, refs in enumerate(REFS):
        prefix = 'name' if j == 0 else 'pos'
        wanted = [prefix+'0', prefix+'0', prefix+'1', prefix+'1']
        blocks = [predictions[i:i+4] for i in range(j*4, 64, 16)]
        pairs = [b[i:i+2] for b in blocks for i in (0,2)]
        scores[refs[0]] = dict(
            correct=sum(a == b for block in blocks for a,b in zip(block, wanted, strict=True)),
            complete=blocks.count(wanted), consistent=sum(x == y for x,y in pairs),
            both=sum(b[i:i+2] == wanted[i:i+2] for b in blocks for i in (0,2)),
            first=sum(b[0] == wanted[0] and b[2] == wanted[2] for b in blocks),
            last=sum(b[1] == wanted[1] and b[3] == wanted[3] for b in blocks))
    return scores


def load_parent():
    if sha(ROOT/'result.json') != PIN:
        raise ValueError('Parent result changed')
    result = read(ROOT/'result.json')
    if (sha(ROOT/'plan.json') != result['plan'] or sha(ROOT/'capture.json') != result['capture']
            or sha(ROOT/'vectors.pt') != read(ROOT/'capture.json')['vectors']
            or prior.plan() != read(ROOT/'plan.json')):
        raise ValueError('Parent inputs changed')
    vectors = torch.load(ROOT/'vectors.pt', weights_only=True, map_location='cpu')
    head = prior.fit_reference(read(ROOT/'plan.json')['train'], vectors)
    if [prior.digest(w.numpy().tobytes()) for w in head] != result['weights']:
        raise ValueError('Nonidentical readout')
    return head, vectors


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    head, old = load_parent()
    words = list(cases())
    if len(set(words)) != 64 or set(words).intersection(old):
        raise ValueError('Overlap')
    root, runner = args.root, prior.runner
    plan = dict(parent=PIN, script=sha(Path(__file__)), texts=words, cap=runner.CAP,
                gate='all four forms for every group', model=runner.loader.WEIGHT_SHA)
    bank, output = root/'vectors.pt', root/'result.json'
    if args.run:
        root.mkdir(exist_ok=False)
        save(root/'plan.json', plan)
        model = runner.load_model()
        tokenizer = prior.completion.audit.transformers.AutoTokenizer.from_pretrained(
            runner.loader.MODEL, local_files_only=True)
        chat = SimpleNamespace(base=model, tokenizer=tokenizer)
        feature = prior.spans.prior.probe.source.dev.feature
        if any(not torch.equal(feature(chat, s), v) for s,v in old.items()):
            raise ValueError('Prior features drifted')
        torch.save({s: feature(chat, s) for s in words}, bank)
        if sha(runner.loader.MODEL/'model.safetensors') != plan['model']:
            raise ValueError('Backbone changed')
        save(root/'capture.json', dict(peak=torch.cuda.max_memory_allocated(), vectors=sha(bank),
                                       plan=sha(root/'plan.json')))
    elif sha(output) != args.verify:
        raise ValueError('Invalid result pin')
    capture = read(root/'capture.json')
    if (capture['vectors'] != sha(bank) or capture['plan'] != sha(root/'plan.json')
            or read(root/'plan.json') != plan or capture['peak'] > runner.CAP):
        raise ValueError('Changed evidence')
    vectors = torch.load(bank, weights_only=True, map_location='cpu')
    pred, scores = zip(*(prior.classify(s, vectors, head) for s in words))
    summary = metrics(list(pred))
    report = dict(capture=sha(root/'capture.json'), pred=list(pred), scores=list(scores), summary=summary,
                  passed=all(v['complete'] == 4 for v in summary.values()))
    if args.run:
        save(output, report)
    elif report != read(output):
        raise ValueError('Result drift')
    print(sha(output), capture['peak'], summary)


if __name__ == '__main__':
    main()
