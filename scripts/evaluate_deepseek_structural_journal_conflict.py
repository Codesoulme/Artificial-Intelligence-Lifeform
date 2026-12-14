"""Verify cross-process stale-writer rejection on a structural journal."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from scripts.deepseek_spora_runtime_chat import (
    attach_structural_selector,
    load_structural_free_chat,
    prepare_structural_profile,
)
from spora.durable import RevisionConflict
from spora.structural_journal import append_event


def append_child(args):
    entry, digest = append_event(
        args.append_journal,
        expected_digest=args.expected_digest,
        base_checkpoint_sha256=args.base_sha256,
        event={
            'key': 7,
            'value': 0,
            'source': 'direct',
            'quality': 1.0,
            'valid_at': None,
            'cursor_before': args.cursor_before,
            'cursor_after': args.cursor_before + 1,
            'pages_before': args.pages,
            'pages_after': args.pages,
            'action': 'new',
        },
    )
    print(json.dumps({
        'sequence': entry['sequence'],
        'journal_sha256': digest,
    }))


def run(args):
    with tempfile.TemporaryDirectory(
        dir=args.output.parent,
        prefix='spora-journal-conflict-',
    ) as temporary:
        profile = Path(temporary) / 'profile.pt'
        prepare_structural_profile(args.checkpoint, profile)
        chat = load_structural_free_chat(
            checkpoint=profile,
            device=args.device,
            journal=True,
        )
        attach_structural_selector(
            chat,
            args.selector,
            gain=args.memory_output_gain,
        )
        expected_digest = chat._working_sha256
        command = [
            sys.executable,
            '-B',
            str(Path(__file__).resolve()),
            '--append-journal',
            str(chat.structural_journal_path),
            '--expected-digest',
            expected_digest,
            '--base-sha256',
            chat.structural_checkpoint_sha256,
            '--cursor-before',
            str(chat.state.cursor),
            '--pages',
            str(len(chat.state.pages)),
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding='utf-8',
        )
        if completed.returncode:
            raise RuntimeError(
                'Journal child append failed\n'
                f'stdout:\n{completed.stdout}\n'
                f'stderr:\n{completed.stderr}'
            )
        child = json.loads(completed.stdout)
        rejected = False
        try:
            chat.observe_sourced(7, 0, 'direct', 1.0)
        except RevisionConflict:
            rejected = True
        result = {
            'format': 'spora-deepseek-structural-journal-conflict-v1',
            'passed': rejected,
            'expected_digest': expected_digest,
            'child': child,
            'parent_rejected': rejected,
            'limitations': [
                'The child appends a synthetic journal event without loading a second model.',
                'The test verifies revision rejection before parent state mutation.',
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        print(json.dumps({
            'passed': result['passed'],
            'child_sequence': child['sequence'],
        }, ensure_ascii=False))
        if not rejected:
            raise ValueError('Stale structural writer was not rejected')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-reply-output-v2/integrated.pt'
        ),
    )
    parser.add_argument(
        '--selector',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-name-address-bridge-v3/selector.pt'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-journal-conflict-v1.json'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--append-journal', type=Path)
    parser.add_argument('--expected-digest')
    parser.add_argument('--base-sha256')
    parser.add_argument('--cursor-before', type=int)
    parser.add_argument('--pages', type=int)
    args = parser.parse_args()
    if args.append_journal is not None:
        if (
            args.expected_digest is None
            or args.base_sha256 is None
            or args.cursor_before is None
            or args.pages is None
        ):
            parser.error('Child append settings are incomplete')
        append_child(args)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        run(args)
