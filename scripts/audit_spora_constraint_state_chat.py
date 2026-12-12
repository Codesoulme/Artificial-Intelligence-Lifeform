"""Audit typed constraint summarization and response compliance on development cases."""

import argparse
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoTokenizer

from scripts.audit_spora_chat_backbones import FILES, MODEL, reply, sha
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest
from spora.research_constraint_state import ConstraintState, check_response


def extract_state(answer):
    start = answer.find('{')
    if start < 0:
        raise ValueError('No JSON object in answer')
    decoder = json.JSONDecoder()
    payload, _ = decoder.raw_decode(answer[start:])
    return payload


def state_from_payload(payload):
    if not isinstance(payload, dict) or set(payload) != {'active', 'revoked'}:
        raise ValueError('Unexpected constraint-state schema')
    state = ConstraintState()
    for item in payload['active']:
        state.add(item['family'], item['value'])
    return state


def evaluate(decoder, tokenizer, cases, limit):
    settings = {
        'device': str(decoder.base.device),
        'deepseek': True,
        'limit': limit,
        'eos': [tokenizer.eos_token_id],
    }
    rows = []
    for preference, dialogue in cases:
        summarize_history = [
            {'role': 'user', 'content': dialogue[0][0]},
            {'role': 'assistant', 'content': dialogue[0][1]},
        ]
        summarize_question = dialogue[1][0]
        summary_generated = reply(
            decoder,
            tokenizer,
            summarize_history,
            summarize_question,
            **settings,
        )
        expected_state = json.loads(dialogue[1][1])
        try:
            summary_payload = extract_state(summary_generated['answer'])
            summary_exact = summary_payload == expected_state
        except (ValueError, KeyError, json.JSONDecodeError):
            summary_payload = None
            summary_exact = False

        final_history = [
            {'role': role, 'content': content}
            for item in preference['context']
            for role, content in (
                ('user', item['content']) if item['role'] == 'user'
                else ('assistant', item['content']),
            )
        ]
        final_generated = reply(
            decoder,
            tokenizer,
            final_history,
            preference['instruction'],
            **settings,
        )
        final_state = state_from_payload(preference['state'])
        failures = check_response(final_generated['answer'], final_state)
        rows.append({
            'id': preference['id'],
            'topic': preference['topic'],
            'variant': preference['variant'],
            'summary_answer': summary_generated['answer'],
            'summary_exact': summary_exact,
            'summary_eos': summary_generated['eos'],
            'response_answer': final_generated['answer'],
            'response_failures': failures,
            'response_passed': not failures,
            'response_eos': final_generated['eos'],
        })
        print(preference['id'], summary_exact, not failures, flush=True)
    return {
        'cases': len(rows),
        'summary_exact': sum(row['summary_exact'] for row in rows),
        'summary_eos': sum(row['summary_eos'] for row in rows),
        'response_passed': sum(row['response_passed'] for row in rows),
        'response_eos': sum(row['response_eos'] for row in rows),
        'rows': rows,
    }


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    data = json.loads(args.data.read_text(encoding='utf-8'))
    if data.get('split') != 'development':
        raise ValueError('Constraint-state audit requires the development split')
    dialogues = data['training']
    preferences = data['preferences']
    if not preferences or len(dialogues) % len(preferences):
        raise ValueError('Development dialogues do not form complete preference cases')
    block_size = len(dialogues) // len(preferences)
    if block_size < 1:
        raise ValueError('Every development preference needs one primary dialogue')
    primary_dialogues = dialogues[::block_size]
    protected = {
        path: sha(path)
        for path in (args.checkpoint, args.data, *(MODEL / name for name in FILES))
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    base.lm_head.to(base.device)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    started = time.perf_counter()
    result = evaluate(
        decoder,
        tokenizer,
        list(zip(preferences, primary_dialogues, strict=True)),
        args.max_new_tokens,
    )
    if frozen_digest(runtime.organism, runtime.state) != identity or any(
            sha(path) != expected for path, expected in protected.items()):
        raise ValueError('A protected input changed during the audit')
    args.output.mkdir(parents=True, exist_ok=False)
    result.update({
        'checkpoint': str(args.checkpoint),
        'data': str(args.data),
        'individual_sha256': identity,
        'sources': {str(path): value for path, value in protected.items()},
        'seconds': time.perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })
    (args.output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({key: result[key] for key in (
        'cases', 'summary_exact', 'summary_eos', 'response_passed', 'response_eos',
    )}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-new-tokens', type=int, default=96)
    options = parser.parse_args()
    if not 1 <= options.max_new_tokens <= 128:
        parser.error('--max-new-tokens must be between 1 and 128')
    main(options)
