"""Paired multi-seed replication of the continuous synthetic journey."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEMO = next((p for p in (REPO/'core'/'journey'/'demo.py',
                         REPO/'github_core'/'core'/'journey'/'demo.py') if p.is_file()), None)
if DEMO is None:
    raise SystemExit('Could not find core/journey/demo.py in this checkout')
SEEDS = tuple(range(112803, 112815))
ARMS = ('core', 'gate_table', 'online', 'table', 'frozen')
FIELDS = ('novel', 'novel_final', 'skill2', 'false_write', 'missed', 'rule_loss',
          'lost', 'restart', 'continued', 'checks', 'wall_ms', 'cpu_ms', 'setup_ms',
          'personal_bytes', 'snapshot_bytes', 'shared_bytes')


def mean(values):
    return sum(values) / len(values)


def ci95(values):
    if len(values) < 2:
        return [mean(values), mean(values)]
    m = mean(values)
    sd = (sum((x-m)**2 for x in values)/(len(values)-1))**.5
    half = 2.201 * sd / len(values)**.5
    return [m-half, m+half]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('new_output_directory', type=Path)
    out = cli.parse_args().new_output_directory.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        for condition, correlated in (('normal', False), ('correlated', True)):
            dest = out / f'{condition}-{seed}'
            command = [sys.executable, '-B', str(DEMO), str(dest), str(seed)]
            if correlated:
                command.append('--correlated')
            subprocess.run(command, check=True)
    print('Completed 24 runs. Next run summarize.py', str(out))


if __name__ == '__main__':
    main()
