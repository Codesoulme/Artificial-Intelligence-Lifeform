"""Compare the current integrated memory reader with all-original language layers."""

import argparse
import time
from pathlib import Path

from audit_awake_feedforward_memory import history_cases
from audit_awake_language_layers import load_layer_pair
from audit_awake_multiturn_layers import CASES, ceval_questions, conversation, score_ceval, score_memory
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from train_awake_replacement_replay import switch


def evaluate(decoder, tokenizer, organism, ceval, position_limit):
    questions = list(ceval_questions(ceval, tokenizer))
    ceval_rows = score_ceval(decoder, questions, position_limit)
    dialogue_rows = [conversation(decoder, tokenizer, case, position_limit,
                                   decoding={'limit': 48}) for case in CASES]
    _, memory_rows = history_cases(organism)
    memory_rows = score_memory(decoder, tokenizer, memory_rows)
    return {
        'ceval': ceval_rows,
        'dialogue': dialogue_rows,
        'memory': memory_rows,
        'summary': {
            'ceval_correct': sum(row['choice'] == row['expected'] for row in ceval_rows),
            'ceval_eligible': sum(row['choice'] is not None for row in ceval_rows),
            'dialogue_first_correct': sum(rows[0]['correct'] for rows in dialogue_rows),
            'dialogue_followup_correct': sum(rows[1]['correct'] for rows in dialogue_rows),
            'dialogue_both_correct': sum(all(row['correct'] for row in rows) for rows in dialogue_rows),
            'dialogue_eos': sum(row['eos'] for rows in dialogue_rows for row in rows),
            'memory_correct': sum(row['correct'] for row in memory_rows),
            'memory_total': len(memory_rows),
        },
    }


def main(output: Path, ceval: Path):
    if output.exists():
        raise FileExistsError(output)
    subjects = ('high_school_chinese', 'logic', 'middle_school_mathematics')
    protected = {
        SOURCE: sha(SOURCE),
        MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
        MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json'),
        MODEL / 'tokenizer_config.json': sha(MODEL / 'tokenizer_config.json'),
        **{ceval / f'{subject}.parquet': sha(ceval / f'{subject}.parquet') for subject in subjects},
    }
    started = time.perf_counter()
    decoder, tokenizer, originals, replacements, organism, _ = load_layer_pair()
    position_limit = decoder.base.config.max_position_embeddings
    variants = {
        'all_original_language_layers': originals,
        'current_integrated_spora_layers': replacements,
    }
    results = {}
    for name, layers in variants.items():
        switch(decoder, layers)
        limit = position_limit
        if layers:
            limit = min((getattr(block, 'max_length', position_limit)
                         for block in layers.values()), default=position_limit)
        results[name] = evaluate(decoder, tokenizer, organism, ceval, limit)
        print(name, results[name]['summary'], flush=True)
    switch(decoder, originals)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during the audit')
    write(output, {
        'format': 'spora-original-language-control-v1',
        'source_sha256': protected[SOURCE],
        'base_weight_sha256': protected[MODEL / 'model.safetensors'],
        'ceval_revision': '617524a',
        'ceval_subjects': subjects,
        'active_replacement_layers': sorted(replacements),
        'results': results,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'sources': {str(path): digest for path, digest in protected.items()},
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.ceval.is_dir():
        parser.error('C-Eval directory does not exist')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output, args.ceval)
