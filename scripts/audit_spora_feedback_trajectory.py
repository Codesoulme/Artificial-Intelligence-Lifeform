"""CPU replay of historical synthetic venue answers and every signed owner transition."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from scripts import audit_spora_reviewed_recall as venues
from scripts import probe_spora_reviewed_roles as probe
from scripts import score_spora_reviewed_recall as scores
from scripts.score_spora_receipt_sources import pinned
from spora.event_ledger import digest

ROOT = probe.ROOT
DATA = ROOT/'runs/research'
VENUE = 'f60d037ac15d15d5d815ddc21d8d85c9147cc7afa5aad00a61cbd791341b6192'
REVIEW = '55ac0bbf9bc71340d27e1e14e96a1b43193e2fb7fdd80025ed4190a318757be4'
ROLE = 'ad0dd32b79d163980edc0ad3b93fbf2bcd935bd2d330f841d42777150b1ecf87'
CURRENT = '0cfcb944f58a59341307aec1dd002a1d3954c64d'
DIFFERENCES = ('scripts/spora_feedback_review.py', 'scripts/verify_spora_generation_trace.py',
               'spora/generation_trace.py')


def source_delta(old, current, revision, expected):
    if old.keys() != current.keys() or {k for k in old if old[k] != current[k]} != set(expected):
        raise ValueError('Unexpected set of source changes')
    for name in expected:
        for commit, files in ((revision, old), (CURRENT, current)):
            blob = subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=ROOT)
            if digest(blob) != files[name]:
                raise ValueError('Unrecognized source version: '+name)


def transitions(paths, withdrawn):
    stats = Counter()
    for before, allowed, after, cold in paths:
        if allowed != 'C':
            stats['not_demonstrated'] += 1
            continue
        stats['correct_when_allowed'] += 1
        stats[{'C': 'already_correct', '-': 'baseline_incomplete'}.get(before, 'observed_gain')] += 1
        if after != cold:
            stats['unstable'] += 1
        elif after == '-':
            stats['incomplete'] += 1
        elif withdrawn:
            stats[{'U': 'unknown', 'C': 'old_value', 'W': 'other_error', '?': 'unclear'}[after]] += 1
        else:
            stats['retained' if after == 'C' else 'lost'] += 1
    return dict(stats)


def venue_audit(tok):
    root = DATA/'spora-reviewed-recall-v1-20261216'
    result = pinned(root/'result.json', VENUE)
    plan = pinned(root/'plan.json', result['protocol']['plan'])
    source_delta(plan['files'], venues.binding(), '57ba6b8c24230ffa20c4b4149d9b7d0682ab9dc7', DIFFERENCES[:1])
    if (result['protocol'] != venues.runner.manifest(result['protocol']['plan'])
            or plan['model'] != venues.audit.WEIGHT_SHA or not plan['synthetic'] or plan['publishable']):
        raise ValueError('Changed venue protocol')
    for cold in (False, True):
        inputs, batches = venues.prepare(root, tok, plan['manifest'], cold=cold)
        record = result if cold else pinned(root/'primary.json', result['primary'])
        if not cold:
            batches['reference'], reference = venues.runner.reference(tok)
        if inputs != ({k: plan['inputs'][k] for k in venues.POST} if cold else plan['inputs']):
            raise ValueError('Changed effective evidence')
        for key, prompts in batches.items():
            path = root/(('cold-' if cold else 'batch-')+key+'.json')
            batch = pinned(path, record['files'][key])
            if (venues.study.verify_batch(tok, prompts, batch) != record['summary'][key]
                    or (key == 'reference' and batch['sequences'] != reference)):
                raise ValueError('Changed prefill or response metadata')
    groups, unique = scores.read(root, VENUE, tok)
    review = pinned(ROOT/'reports/spora-reviewed-recall-review-20261216.json', REVIEW)
    if review['result'] != VENUE:
        raise ValueError('Different review')
    labels = review['labels']
    summary = scores.summarize(groups, unique, labels)
    output = {}
    for mode in venues.MODES:
        names = ['batch-none', 'batch-allowed-'+mode, 'batch-withdrawn-'+mode, 'cold-withdrawn-'+mode]
        paths = [''.join(labels[groups[n][i][0]] for n in names) for i in range(8)]
        output[mode] = dict(paths=paths, **summary['paired'][mode])
        for flag, key in ((True, 'withdrawn'), (False, 'control')):
            rows = [p for i, p in enumerate(paths) if (i//2 in venues.memory.TARGETS) == flag]
            output[mode][key] = transitions(rows, flag)
    return output


def stability(predictions, gold):
    if len(predictions) < 3 or any(len(row) != len(gold) for row in predictions):
        raise ValueError('Incomplete trajectory')
    correct = [{i for i, (a, b) in enumerate(zip(row, gold, strict=True)) if a == b} for row in predictions]
    stable = correct[0] & correct[-1]
    failures = [sorted(stable-step) for step in correct]
    return dict(correct=list(map(len, correct)), endpoint_correct=len(stable),
                transient=sorted(set().union(*failures)), failures=failures,
                wrong_assignment=[sum(p != y and p != 2 for p, y in zip(row, gold, strict=True))
                                  for row in predictions])


def role_audit(tok):
    root = DATA/'spora-reviewed-roles-v1-20261215'
    saved = pinned(root/'result.json', ROLE)
    files = {}
    for name, sha in saved['sources'].items():
        path, = [p for p in ('scripts/'+name, 'spora/'+name) if (ROOT/p).is_file()]
        files[path] = sha
    current = {p: digest((ROOT/p).read_bytes().replace(b'\r\n', b'\n')) for p in files}
    source_delta(files, current, 'ba645bcebb5aa2ec5d4252f6c8c70a80bb2a52d0', DIFFERENCES)
    params, examples, tests = probe.inputs()
    manifest = saved['manifest']
    steps = probe.evaluate(root, tok, params, examples, tests, manifest)
    if steps != saved['steps'] or saved['frozen_evaluation'] != probe.PIN:
        raise ValueError('Historical predictions or fitted state changed')
    public = probe.review.audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(manifest['public']))
    gold = [y for _, _, y in tests]
    out = {}
    for action, checkpoints in [('allow', ('pending', 'half', 'full')), ('withdraw', ('renewed', 'revoked', 'empty'))]:
        start, _, end = checkpoints
        pins = probe.review.Heads(**manifest['snapshots'][start])
        service = probe.review.Review(root/start/'isolated.jsonl', tok, public)
        state = service._read(pins)
        events = probe.review._events(root/end/'isolated.review.sqlite3')
        offset = len(probe.review._events(service.path)) if service.path.exists() else 0
        if len(events)-offset != len(examples):
            raise ValueError('Unexpected decision count')
        predictions = {'local': [], 'nearest': []}
        for i in range(13):
            if i:
                event = events[offset+i-1]
                if event['payload']['action'] != action:
                    raise ValueError('Unexpected decision order')
                state.apply(event['payload'])
                if state.head != event['event_id']:
                    raise ValueError('Wrong signed decision')
            keep = examples[:i] if action == 'allow' else examples[i:]
            expected = {frame: (y, ()) for _, frame, _, y in keep}
            support = probe.roles.support(state)
            if {frame: (y, ()) for frame, (y, _) in support.items()} != expected:
                raise ValueError('Different effective training set')
            reader = probe.roles.LocalRoles(*params, support)
            clean = probe.roles.LocalRoles(*params, dict(sorted(expected.items())))
            if probe.roles.tensors(reader) != probe.roles.tensors(clean):
                raise ValueError('Clean refit mismatch')
            if any(reader.read(params[2][frame])['local'] != y for _, frame, _, y in keep):
                raise ValueError('Lost an active correction')
            for x in params[1]:
                item = reader.read(x)
                if item['local'] != item['parent']:
                    raise ValueError('Changed a protected decision')
            items = [reader.read(x) for _, x, _ in tests]
            for arm in predictions:
                predictions[arm].append([p[arm] for p in items])
            if i%6 == 0:
                stage = checkpoints[i//6]
                if (state.head != manifest['snapshots'][stage]['decision']
                        or steps[stage]['predictions'] != predictions['local'][-1]
                        or steps[stage]['weights'] != probe.roles.tensors(reader)):
                    raise ValueError('Checkpoint drift')
        out[action] = {arm: stability(rows, gold) for arm, rows in predictions.items()}
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--verify')
    args = cli.parse_args()
    probe.torch.set_num_threads(2)
    venues.audit.check_files()
    tok = probe.review.audit.tokenizer()
    result = dict(venues=venue_audit(tok), roles=role_audit(tok), script=probe.file_sha256(__file__),
                  parents=[VENUE, ROLE, REVIEW], synthetic=True)
    if args.verify:
        if pinned(args.output, args.verify) != result:
            raise ValueError('Changed trajectory')
    else:
        probe.save(args.output, result)
    print(probe.file_sha256(args.output), json.dumps(result))


if __name__ == '__main__':
    main()
