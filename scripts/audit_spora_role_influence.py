"""Offline ablation only: separate neighborhood selection from jointly fitted score changes."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_reviewed_roles as probe

PIN = 'ad0dd32b79d163980edc0ad3b93fbf2bcd935bd2d330f841d42777150b1ecf87'
SOURCE = ROOT/'runs/research/spora-reviewed-roles-v1-20261215'


def intervention(gate, scores, vector):
    decision = gate.read(vector)
    if decision['nearest_key'] is None:
        return decision['parent']
    return int((vector @ scores.base + scores.bank.read(vector)).argmax())


def audit():
    path = SOURCE/'result.json'
    if probe.file_sha256(path) != PIN:
        raise ValueError('Changed historical experiment')
    saved = probe.read(path)
    inputs, examples, tests = probe.inputs()
    tok = probe.review.audit.tokenizer()
    if probe.evaluate(SOURCE, tok, inputs, examples, tests, saved['manifest']) != saved['steps']:
        raise ValueError('Failed to reproduce withdrawn historical states')
    # Hypothetical omissions at the frozen full snapshot, not new grants in the current profile.
    def fit(indices):
        support = {examples[i][1]: (examples[i][3], ()) for i in indices}
        return probe.roles.LocalRoles(*inputs, dict(sorted(support.items())))

    full = fit(range(12))
    before, after = (saved['steps'][key]['predictions'] for key in ('half', 'full'))
    focus = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    rows = []
    omissions = [(i,) for i in range(6)] + [c for n in range(7) for c in combinations(range(6, 12), n)]
    for removed in omissions:
        reader = fit(set(range(12))-set(removed))
        guesses = [reader.read(x)['local'] for _, x, _ in tests]
        if (guesses != [intervention(reader, reader, x) for _, x, _ in tests]
                or (not removed and guesses != after) or (len(removed) == 6 and guesses != before)):
            raise ValueError('Intervention does not reconstruct observed classifications')
        rows.append(dict(removed=list(removed), changed=[i for i, g in enumerate(guesses) if g != after[i]],
                         refit=[guesses[i] for i in focus],
                         gate_only=[intervention(reader, full, tests[i][1]) for i in focus],
                         scores_only=[intervention(full, reader, tests[i][1]) for i in focus]))
    return dict(source=PIN, script=probe.file_sha256(__file__), focus=focus, gold=[tests[i][2] for i in focus],
                rows=rows, synthetic=True, publishable=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify', metavar='SHA256')
    args = parser.parse_args()
    probe.torch.set_num_threads(2)
    report = audit()
    if args.verify:
        if probe.file_sha256(args.output) != args.verify or probe.read(args.output) != report:
            raise ValueError('Ablation replay drift')
    else:
        probe.save(args.output, report)
    print(probe.file_sha256(args.output), report['focus'], report['gold'])
    for row in report['rows']:
        if len(row['removed']) in (0, 1, 6):
            print(row)
