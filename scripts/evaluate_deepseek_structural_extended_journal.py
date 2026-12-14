"""Verify structured-text and historical-resolution journal replay."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts.deepseek_spora_runtime_chat import (
    attach_structural_selector,
    load_structural_free_chat,
    prepare_structural_profile,
    structural_profile_status,
)
from spora.growing import query
from spora.internal_memory import read_provenance
from spora.structural_entities import KEYS
from spora.value_vocabulary import VALUE_WORDS


STRUCTURED_KEY = KEYS[4]
IDENTITY = '小梅'
FIRST_FACT = '喜欢喝茶'
FINAL_FACT = '喜欢喝咖啡'
QUERY = '小梅喜欢喝什么？'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def find_deferred_event(chat):
    device = next(chat.organism.parameters()).device
    for key in range(chat.organism.config.key_count):
        for event in range(chat.state.cursor):
            provenance = read_provenance(
                chat.organism,
                chat.state,
                key,
                event,
            )
            if (
                provenance.get('action') != 'defer'
                or 'reason' in provenance
                or provenance.get('source') not in ('direct', 'report')
                or type(provenance.get('valid_at')) is not int
            ):
                continue
            keys = torch.tensor([key], dtype=torch.long, device=device)
            modes = torch.ones_like(keys)
            times = torch.full_like(keys, event)
            logits = query(
                chat.organism,
                chat.state,
                keys,
                modes,
                times,
            )
            value = int(logits.argmax(-1)[0])
            if 0 <= value < len(VALUE_WORDS):
                return {
                    'key': key,
                    'event': event,
                    'value': value,
                    'valid_at': provenance['valid_at'],
                    'source': provenance['source'],
                }
    return None


def create_deferred_event(chat):
    device = next(chat.organism.parameters()).device
    attempts = []
    for key in KEYS:
        keys = torch.tensor([key], dtype=torch.long, device=device)
        zeros = torch.zeros_like(keys)
        current = int(
            query(
                chat.organism,
                chat.state,
                keys,
                zeros,
                zeros,
            ).argmax(-1)[0]
        )
        if current == chat.organism.config.unknown:
            continue
        for value in range(len(VALUE_WORDS)):
            if value == current:
                continue
            decision = chat.observe_sourced(
                key,
                value,
                'direct',
                0.1,
                0,
            )
            attempts.append(decision)
            if decision['current_write']:
                break
            event = decision['history_time']
            provenance = read_provenance(
                chat.organism,
                chat.state,
                key,
                event,
            )
            times = torch.full_like(keys, event)
            modes = torch.ones_like(keys)
            observed = int(
                query(
                    chat.organism,
                    chat.state,
                    keys,
                    modes,
                    times,
                ).argmax(-1)[0]
            )
            if (
                provenance.get('action') == 'defer'
                and provenance.get('source') in ('direct', 'report')
                and type(provenance.get('valid_at')) is int
                and observed == value
            ):
                return {
                    'key': key,
                    'event': event,
                    'value': value,
                    'valid_at': provenance['valid_at'],
                    'source': provenance['source'],
                    'attempts': attempts,
                }
    return None


def write_profile(args):
    prepare_structural_profile(args.checkpoint, args.profile)
    chat = load_structural_free_chat(
        checkpoint=args.profile,
        device=args.device,
        journal=True,
    )
    attach_structural_selector(
        chat,
        args.selector,
        gain=args.memory_output_gain,
    )
    first = chat.observe_structured_text(
        STRUCTURED_KEY,
        IDENTITY,
        FIRST_FACT,
        query_text=QUERY,
    )
    correction = chat.observe_structured_text(
        STRUCTURED_KEY,
        IDENTITY,
        FINAL_FACT,
        query_text=QUERY,
        replace_existing=True,
    )
    if (
        first['action'] != 'structured_text_written'
        or correction['action'] != 'structured_text_written'
    ):
        raise ValueError('Structured text writes were not accepted')
    deferred = find_deferred_event(chat)
    if deferred is None:
        deferred = create_deferred_event(chat)
    if deferred is None:
        raise ValueError('Unable to construct a deferred history event')
    resolution = chat.resolve_historical(
        deferred['key'],
        deferred['event'],
        value=deferred['value'],
        valid_at=deferred['valid_at'],
        decision='confirm',
    )
    record = chat.read_structured_text(STRUCTURED_KEY)
    result = {
        'first': first,
        'correction': correction,
        'record': record,
        'deferred': deferred,
        'resolution': resolution,
        'status': structural_profile_status(chat),
    }
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    return result


def read_profile(args):
    chat = load_structural_free_chat(
        checkpoint=args.child_profile,
        device=args.device,
        journal=True,
    )
    attach_structural_selector(
        chat,
        args.selector,
        gain=args.memory_output_gain,
    )
    record = chat.read_structured_text(STRUCTURED_KEY)
    child = json.loads(
        args.child_input.read_text(encoding='utf-8')
    )
    deferred = child['deferred']
    resolution = chat.organism.historical_resolutions.lookup(
        deferred['key'],
        deferred['event'],
    )
    return {
        'record': record,
        'resolution': resolution,
        'status': structural_profile_status(chat),
        'identity_correct': (
            record is not None and record['identity_text'] == IDENTITY
        ),
        'fact_correct': (
            record is not None and record['fact_text'] == FINAL_FACT
        ),
        'resolution_correct': (
            resolution is not None
            and resolution['key'] == deferred['key']
            and resolution['event'] == deferred['event']
            and resolution['value'] == deferred['value']
            and resolution['valid_at'] == deferred['valid_at']
            and resolution['decision'] == 'confirm'
        ),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous extended journal result')
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True)
    args.profile = args.output_dir / 'profile.pt'
    parent_report = args.output_dir / 'parent-report.json'
    child_report = args.output_dir / 'child-report.json'
    written = write_profile(args)
    parent_report.write_text(
        json.dumps(written, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    command = [
        sys.executable,
        '-B',
        str(Path(__file__).resolve()),
        '--checkpoint',
        str(args.checkpoint),
        '--selector',
        str(args.selector),
        '--device',
        args.device,
        '--memory-output-gain',
        str(args.memory_output_gain),
        '--child-profile',
        str(args.profile),
        '--child-input',
        str(parent_report),
        '--child-report',
        str(child_report),
    ]
    child_attempts = []
    completed = None
    for attempt in range(2):
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding='utf-8',
        )
        child_attempts.append({
            'attempt': attempt + 1,
            'returncode': completed.returncode,
            'stdout_tail': completed.stdout[-1000:],
            'stderr_tail': completed.stderr[-1000:],
        })
        if completed.returncode == 0:
            break
        time.sleep(3)
    if completed.returncode:
        raise RuntimeError(
            'Extended journal reload failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    child = json.loads(child_report.read_text(encoding='utf-8'))
    passed = (
        child['identity_correct']
        and child['fact_correct']
        and child['resolution_correct']
        and child['status']['journal_events']
        == written['status']['journal_events']
    )
    result = {
        'format': 'spora-deepseek-structural-extended-journal-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'written': written,
        'child': child,
        'child_attempts': child_attempts,
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'One structured-text record with one explicit correction is covered.',
            'One deferred historical event is explicitly confirmed.',
            'The journal still needs automatic schema migration tooling.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'identity_correct': child['identity_correct'],
        'fact_correct': child['fact_correct'],
        'resolution_correct': child['resolution_correct'],
        'journal_events': child['status']['journal_events'],
    }, ensure_ascii=False))
    if not passed:
        raise ValueError('Extended journal verification failed')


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
        '--output-dir',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-extended-journal-v3'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--child-profile', type=Path)
    parser.add_argument('--child-input', type=Path)
    parser.add_argument('--child-report', type=Path)
    args = parser.parse_args()
    if (
        args.child_profile is not None
        or args.child_input is not None
        or args.child_report is not None
    ):
        if (
            args.child_profile is None
            or args.child_input is None
            or args.child_report is None
        ):
            parser.error('Fresh-process mode requires profile, input and report')
        child = read_profile(args)
        args.child_report.write_text(
            json.dumps(child, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
    else:
        run(args)
