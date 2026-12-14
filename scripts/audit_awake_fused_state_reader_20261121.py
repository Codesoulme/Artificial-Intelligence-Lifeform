"""Reload and audit a trained fused SPORA state reader."""

import argparse
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_language_layers import load_layer_pair
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions, score_memory
from audit_awake_original_all_control_20261121 import evaluate
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from train_awake_fused_state_reader_20261121 import configure_fused_state


def score(decoder, tokenizer, organism, ceval, alternate):
    result = evaluate(decoder, tokenizer, organism, ceval,
                      decoder.base.config.max_position_embeddings)
    alternate_rows = score_memory(decoder, tokenizer, alternate)
    result['alternate_memory'] = alternate_rows
    result['summary']['alternate_memory_correct'] = sum(row['correct'] for row in alternate_rows)
    return result


def main(output: Path, candidate: Path, ceval: Path):
    if output.exists():
        raise FileExistsError(output)
    report = read(candidate.parent / 'result.json')
    candidate_hash = sha(candidate)
    if report.get('reader_sha256') != candidate_hash:
        raise ValueError('Candidate digest does not match its training report')
    expected_source = report['sources'][str(SOURCE)]
    expected_base = report['sources'][str(MODEL / 'model.safetensors')]
    if expected_source != sha(SOURCE) or expected_base != sha(MODEL / 'model.safetensors'):
        raise ValueError('Candidate source binding does not match the current files')
    sources = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json',
               MODEL / 'tokenizer_config.json', candidate,
               *(ceval / f'{subject}.parquet' for subject in CEVAL_SUBJECTS))
    protected = {path: sha(path) for path in sources}
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, report['fraction'])
    alternate_history = tuple((key, name, (earlier + 2) % 8, (current + 2) % 8)
                              for key, name, earlier, current in HISTORY)
    _, alternate = history_cases(organism, alternate_history)
    baseline = score(decoder, tokenizer, organism, ceval, alternate)
    payload = torch.load(candidate, map_location='cpu', weights_only=True)
    if payload.get('format') != 'spora-fused-state-reader-v1':
        raise ValueError('Unexpected state reader candidate format')
    decoder.reader.load_state_dict(payload['state'], strict=True)
    reloaded = score(decoder, tokenizer, organism, ceval, alternate)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during the audit')
    write(output, {
        'format': 'spora-fused-state-reader-reload-audit-v1',
        'candidate_sha256': candidate_hash,
        'fraction': report['fraction'],
        'baseline': baseline,
        'reloaded': reloaded,
        'sources': {str(path): digest for path, digest in protected.items()},
        'seconds': time.perf_counter() - started,
    })
    print('Baseline', baseline['summary'], flush=True)
    print('Reloaded', reloaded['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.ceval.is_dir():
        parser.error('Expected an existing C-Eval directory')
    main(args.output, args.candidate, args.ceval)
