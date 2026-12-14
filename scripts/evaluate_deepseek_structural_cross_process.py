"""Verify structural SPORA memory after a fresh-process checkpoint reload."""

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

from scripts.deepseek_named_binding_probe import KEYS, NAMES
from scripts.deepseek_spora_runtime_chat import (
    attach_structural_selector,
    load_structural_free_chat,
)
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.internal_memory import observe_sourced
from spora.value_vocabulary import VALUE_WORDS


MODEL = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'
NAME = NAMES[0]
KEY = KEYS[0]
OLD_VALUE = 1
NEW_VALUE = 2
OLD_WORD = VALUE_WORDS[OLD_VALUE]
NEW_WORD = VALUE_WORDS[NEW_VALUE]
QUESTIONS = (
    (f'{NAME}当前的值是多少？', 'current', KEY, NEW_WORD),
    (f'{NAME}现在记录的饮品是什么？', 'current', KEY, NEW_WORD),
    (f'{NAME}之前的值是多少？', 'past', KEY, OLD_WORD),
    (f'{NAME}过去记录的饮品是什么？', 'past', KEY, OLD_WORD),
    (f'{NAME}更新后的值是多少？', 'later', KEY, NEW_WORD),
    (f'{NAME}后来记录的饮品是什么？', 'later', KEY, NEW_WORD),
    (f'对象{KEY}当前的值是多少？', 'current', KEY, NEW_WORD),
    (f'对象{KEY}之前的值是多少？', 'past', KEY, OLD_WORD),
)
UNKNOWN_QUESTION = '阿松现在的饮品是什么？'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_event(organism, state, key, value):
    state, decision = observe_sourced(
        organism,
        state,
        key,
        value,
        'direct',
        1.0,
    )
    if not decision['current_write']:
        raise ValueError('Controlled cross-process write was rejected')
    return state


def write_checkpoint(args):
    from spora.integrated_checkpoint import save_integrated

    chat = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device=args.device,
    )
    state = fresh_controlled_state(chat.organism)
    state = write_event(
        chat.organism,
        state,
        KEY,
        OLD_VALUE,
    )
    state = write_event(
        chat.organism,
        state,
        KEY,
        NEW_VALUE,
    )
    if state.cursor != 2 or not state.pages:
        raise ValueError('Controlled history was not allocated')
    save_integrated(
        args.state_output,
        chat.organism,
        state,
        chat.decoder.reader,
        MODEL,
        chat.decoder.layer_indices,
        replacements=chat._replacements(),
        output_adapter=chat.decoder.output_adapter,
    )
    summary = {
        'state_cursor': state.cursor,
        'pages': len(state.pages),
        'key': KEY,
        'old_value': OLD_VALUE,
        'new_value': NEW_VALUE,
    }
    del state
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def read_in_fresh_process(args):
    chat = load_structural_free_chat(
        checkpoint=args.child_load,
        device=args.device,
    )
    attach_structural_selector(
        chat,
        args.selector,
        gain=args.memory_output_gain,
    )
    rows = []
    for question, mode, expected_key, expected in QUESTIONS:
        result = chat.structural_memory_answer(
            question,
            max_new_tokens=args.max_new_tokens,
        )
        rows.append({
            'question': question,
            'mode': mode,
            'expected_key': expected_key,
            'expected': expected,
            'result': result,
            'passed': (
                result.get('entity_known') is True
                and result.get('memory_known') is True
                and result.get('predicted_key') == expected_key
                and result.get('memory_mode') == mode
                and expected in (result.get('answer') or '')
            ),
        })
    unknown = chat.structural_memory_answer(
        UNKNOWN_QUESTION,
        max_new_tokens=args.max_new_tokens,
    )
    rows.append({
        'question': UNKNOWN_QUESTION,
        'mode': None,
        'expected_key': None,
        'expected': None,
        'result': unknown,
        'passed': (
            unknown.get('entity_known') is False
            and unknown.get('memory_known') is False
            and unknown.get('answer') is None
        ),
    })
    child = {
        'format': 'spora-deepseek-structural-cross-process-child-v1',
        'checkpoint': str(args.child_load),
        'state_cursor': chat.state.cursor,
        'pages': len(chat.state.pages),
        'known_names': list(chat.structural_known_names),
        'rows': rows,
        'passed': sum(row['passed'] for row in rows),
        'questions': len(rows),
    }
    return child


def run_child(args):
    child = read_in_fresh_process(args)
    args.child_report.parent.mkdir(parents=True, exist_ok=True)
    args.child_report.write_text(
        json.dumps(child, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def run_parent(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous cross-process result')
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True)
    args.state_output = args.output_dir / 'integrated.pt'
    child_report_path = args.output_dir / 'child-report.json'
    written = write_checkpoint(args)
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
        '--max-new-tokens',
        str(args.max_new_tokens),
        '--child-load',
        str(args.state_output),
        '--child-report',
        str(child_report_path),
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
            'Fresh-process reload failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    child = json.loads(child_report_path.read_text(encoding='utf-8'))
    passed = (
        written['state_cursor'] == child['state_cursor']
        and written['pages'] == child['pages']
        and child['passed'] == child['questions']
    )
    result = {
        'format': 'spora-deepseek-structural-cross-process-v1',
        'source_checkpoint': str(args.checkpoint),
        'saved_checkpoint': str(args.state_output),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'saved_checkpoint_sha256': file_sha(args.state_output),
        'selector': str(args.selector),
        'written': written,
        'child': child,
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'One controlled entity key covers the reload test.',
            'Explicit current/past/later question templates are used.',
            'The finite eight-value vocabulary remains in force.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'child_passed': child['passed'],
        'questions': child['questions'],
        'state_cursor': child['state_cursor'],
        'pages': child['pages'],
    }, ensure_ascii=False))
    if not passed:
        raise ValueError('Cross-process structural memory verification failed')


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
            / 'runs/research/deepseek-spora-structural-name-address-bridge-v2/selector.pt'
        ),
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-cross-process-v2'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--child-load', type=Path)
    parser.add_argument('--child-report', type=Path)
    args = parser.parse_args()
    if (
        not 0 < args.memory_output_gain <= 256
        or not 1 <= args.max_new_tokens <= 256
    ):
        parser.error('Cross-process evaluation settings are invalid')
    if args.child_load is not None or args.child_report is not None:
        if args.child_load is None or args.child_report is None:
            parser.error('Fresh-process mode requires load and report paths')
        run_child(args)
    else:
        args.state_output = None
        run_parent(args)
