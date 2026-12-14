"""Recompute semantic-role metrics from the sealed result without loading the model."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_semantics as probe

PIN = '9556b15322bcc4f6f74f8e731b259bcb2265ed81494e33adf6ee1cb62282ab01'


def audit(path):
    if probe.sha(path) != PIN:
        raise ValueError('Unexpected semantic result')
    result = probe.read(path)
    rows = probe.inputs()
    if probe.sha(path.parent/'manifest.json') != result['manifest']:
        raise ValueError('Invalid result manifest')
    for split in ('train', 'dev', 'one', 'two'):
        current = [r for r in rows if r['split'] == split]
        labels = [r['label'] for r in current]
        saved = result['result'][split]
        if saved['labels'] != labels:
            raise ValueError('Changed labels: '+split)
        expected = probe.study.score(labels, saved['pred'], current)
        if expected != saved['model']:
            raise ValueError('Metric drift: '+split+'/model')
        for method, pred in (('first', probe.study.first_name(current)),
                             ('question', probe.study.question_only(current))):
            expected = probe.study.score(labels, pred, current)
            if expected != saved[method]:
                raise ValueError('Metric drift: '+split+'/'+method)
        print(split, result['result'][split]['model'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    audit(args.result)
