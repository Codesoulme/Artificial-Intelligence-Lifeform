"""Inspect first-token logits for alternate historical memory queries."""

import argparse
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_awake_dialogue_recovery import memory_logits


def encode_prompt(tokenizer, question):
    rendered = tokenizer.apply_chat_template(
        [dict(role='user', content=question)], tokenize=False,
        add_generation_prompt=True) + '</think>\n\n'
    return tokenizer.encode(rendered, add_special_tokens=False)


def inspect(decoder, tokenizer, rows, top_k):
    result = []
    for question, expected, controls, _ in rows:
        prompt = encode_prompt(tokenizer, question)
        target = tokenizer.encode(expected, add_special_tokens=False) + [tokenizer.eos_token_id]
        logits = memory_logits(decoder, prompt, target, controls).detach().float().cpu()
        first = logits[0]
        values, indices = first.topk(top_k)
        result.append({
            'question': question,
            'expected': expected,
            'expected_tokens': target,
            'expected_first_rank': int((first > first[target[0]]).sum().item()) + 1,
            'expected_first_logit': float(first[target[0]]),
            'top_tokens': [
                {'token_id': int(index), 'text': tokenizer.decode([int(index)]),
                 'logit': float(value)}
                for value, index in zip(values, indices, strict=True)
            ],
        })
    return result


def main(output: Path, candidate: Path, top_k: int):
    if output.exists():
        raise FileExistsError(output)
    report = read(candidate.parent / 'result.json')
    candidate_hash = sha(candidate)
    if report.get('reader_sha256') != candidate_hash:
        raise ValueError('Candidate digest does not match its report')
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, report['fraction'])
    alternate_history = tuple((key, name, (earlier + 2) % 8, (current + 2) % 8)
                              for key, name, earlier, current in HISTORY)
    _, alternate = history_cases(organism, alternate_history)
    before = inspect(decoder, tokenizer, alternate, top_k)
    payload = torch.load(candidate, map_location='cpu', weights_only=True)
    decoder.reader.load_state_dict(payload['state'], strict=True)
    after = inspect(decoder, tokenizer, alternate, top_k)
    sources = (SOURCE, MODEL / 'model.safetensors', candidate)
    hashes = {str(path): sha(path) for path in sources}
    write(output, {
        'format': 'spora-fused-state-history-logit-audit-v1',
        'candidate_sha256': candidate_hash,
        'before': before,
        'after': after,
        'sources': hashes,
        'seconds': time.perf_counter() - started,
    })
    print('before', [(row['expected'], row['expected_first_rank']) for row in before], flush=True)
    print('after', [(row['expected'], row['expected_first_rank']) for row in after], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=8)
    args = parser.parse_args()
    if args.top_k < 2:
        parser.error('Expected top-k >= 2')
    main(args.output, args.candidate, args.top_k)
