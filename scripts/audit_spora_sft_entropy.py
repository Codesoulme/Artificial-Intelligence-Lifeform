"""Measure answer-token entropy and NLL drift between two SPORA checkpoints."""

import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoTokenizer

from scripts.audit_spora_chat_backbones import FILES
from scripts.deepseek_local_baseline import MODEL, sha
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.train_named_memory_dialogue import examples
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest


def select_requests(groups, per_group):
    selected = []
    for name in ('foundations', 'correction', 'reviewed', 'varied', 'composition'):
        rows = groups[name]
        if len(rows) < per_group:
            raise ValueError(f'Not enough anchor rows in {name}')
        # Fixed spread preserves the group mixture without relying on shuffle order.
        indices = [index * (len(rows) - 1) // (per_group - 1) for index in range(per_group)]
        selected.extend((name, index, rows[index]) for index in indices)
    return selected


def metric_rows(runtime, tokenizer, requests):
    decoder = runtime.decoder.eval().requires_grad_(False)
    device = decoder.base.device
    rows = []
    for group, index, request in requests:
        prompt, target, *_ = request
        inputs = torch.tensor([prompt + target[:-1]], dtype=torch.long, device=device)
        labels = torch.tensor(target, dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = decoder(
                input_ids=inputs,
                logits_to_keep=len(target),
                use_cache=False,
            ).logits[0].float()
            log_probs = logits.log_softmax(-1)
            token_entropy = -(log_probs.exp() * log_probs).sum(-1)
            token_nll = -log_probs.gather(-1, labels[:, None]).squeeze(-1)
        rows.append({
            'group': group,
            'index': index,
            'answer_tokens': len(target),
            'mean_entropy': float(token_entropy.mean()),
            'mean_nll': float(token_nll.mean()),
        })
    return rows


def summarize(rows):
    by_group = {}
    for row in rows:
        by_group.setdefault(row['group'], []).append(row)
    result = {}
    for group, values in sorted(by_group.items()):
        result[group] = {
            'requests': len(values),
            'answer_tokens': sum(row['answer_tokens'] for row in values),
            'mean_entropy': sum(row['mean_entropy'] for row in values) / len(values),
            'mean_nll': sum(row['mean_nll'] for row in values) / len(values),
        }
    result['all'] = {
        'requests': len(rows),
        'answer_tokens': sum(row['answer_tokens'] for row in rows),
        'mean_entropy': sum(row['mean_entropy'] for row in rows) / len(rows),
        'mean_nll': sum(row['mean_nll'] for row in rows) / len(rows),
    }
    return result


def measure(checkpoint, tokenizer, requests):
    base = load_full_streamed(stage_output_projection=True)
    base.lm_head.to(base.device)
    runtime = load_integrated_runtime(checkpoint, base, MODEL, disposable_base=True)
    identity = frozen_digest(runtime.organism, runtime.state)
    rows = metric_rows(runtime, tokenizer, requests)
    del runtime
    del base
    gc.collect()
    torch.cuda.empty_cache()
    return rows, identity


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1 <= args.per_group <= 32:
        raise ValueError('per_group must be between 1 and 32')
    protected = {
        path: sha(path)
        for path in (args.parent, args.candidate, args.dialogue_data, *(MODEL / name for name in FILES))
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    groups = examples(
        tokenizer,
        varied=True,
        composition=True,
        dialogue_data=(args.dialogue_data,),
    )
    requests = select_requests(groups, args.per_group)
    torch.set_num_threads(2)
    started = time.perf_counter()
    parent_rows, parent_identity = measure(args.parent, tokenizer, requests)
    candidate_rows, candidate_identity = measure(args.candidate, tokenizer, requests)
    if parent_identity != candidate_identity:
        raise ValueError('Checkpoints do not share the same individual state')
    if any(sha(path) != expected for path, expected in protected.items()):
        raise ValueError('A protected input changed during the audit')
    parent_summary = summarize(parent_rows)
    candidate_summary = summarize(candidate_rows)
    delta = {
        group: {
            'entropy': candidate_summary[group]['mean_entropy'] - parent_summary[group]['mean_entropy'],
            'nll': candidate_summary[group]['mean_nll'] - parent_summary[group]['mean_nll'],
        }
        for group in parent_summary
    }
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        'parent': str(args.parent),
        'candidate': str(args.candidate),
        'dialogue_data': str(args.dialogue_data),
        'individual_sha256': parent_identity,
        'sources': {str(path): value for path, value in protected.items()},
        'parent_summary': parent_summary,
        'candidate_summary': candidate_summary,
        'delta': delta,
        'parent_rows': parent_rows,
        'candidate_rows': candidate_rows,
        'seconds': time.perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    }
    (args.output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(delta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('dialogue_data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--per-group', type=int, default=8)
    args = parser.parse_args()
    main(args)
