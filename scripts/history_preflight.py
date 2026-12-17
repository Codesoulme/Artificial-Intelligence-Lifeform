"""Measure Windows import costs before an optional frozen history probe."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import shutil

from scripts.p114_disk_story_dedupe import memory_info
from scripts.p114_real_pilot import sysmem

MIB = 1024**2
IMPORT_MIN = 4700
# Conservative early stop before the probe's own authoritative checks.
LOAD_MIN = 3458


def snapshot():
    info = memory_info()
    physical, commit = sysmem()
    return dict(physical_free=physical, commit_free=commit,
                disk_free=shutil.disk_usage(os.environ['SystemRoot']).free,
                process_commit=info['commit'], process_peak=info['peak_commit'])


def check(stage, minimum=LOAD_MIN, *, vram=None, vram_min=None):
    sample = snapshot()
    limits = dict(physical_free=2048, commit_free=minimum, disk_free=2048)
    if vram is not None:
        sample['vram_free'] = vram
        limits['vram_free'] = vram_min
    failed = [key for key, limit in limits.items() if sample[key] < limit * MIB]
    print(json.dumps(dict(stage=stage, mib={k: v // MIB for k, v in sample.items()},
                          minimum_mib=limits, failed=failed)), flush=True)
    if failed:
        raise RuntimeError(f"Stopped after {stage}: {', '.join(failed)}")


def run(reverse_output=None, *, crossed_output=None, crossed_reverse=False, holdout=False):
    if (reverse_output and crossed_output) or ((crossed_reverse or holdout) and not crossed_output):
        raise ValueError('Choose a single output and protocol')
    output = reverse_output or crossed_output
    if output is not None and output.exists():
        raise FileExistsError(output)
    check('python', IMPORT_MIN)
    torch = import_module('torch')
    check('torch ' + torch.__version__)
    if not torch.version.cuda:
        raise RuntimeError('CUDA build required')
    transformers = import_module('transformers')
    check('transformers ' + transformers.__version__)
    probe = import_module('scripts.probe_spora_history_intervention')
    minimum = (probe.STARTUP + 1024**3 + MIB - 1) // MIB
    check('probe', minimum)
    torch.set_num_threads(2)
    free, _ = torch.cuda.mem_get_info()
    check('cuda', minimum, vram=free, vram_min=(probe.CAP + MIB - 1) // MIB + 256)
    if reverse_output is not None:
        probe.main([str(reverse_output), '--reverse'])
    elif crossed_output is not None:
        protocol = '--holdout' if holdout else '--crossed'
        probe.main([str(crossed_output), protocol] + (['--reverse'] if crossed_reverse else []))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument('--reverse-output', type=Path, help='Run the original probe after checks pass')
    outputs.add_argument('--crossed-output', type=Path)
    parser.add_argument('--crossed-reverse', action='store_true')
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
