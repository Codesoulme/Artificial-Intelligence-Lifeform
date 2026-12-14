"""Reload and verify a saved original-backbone dialogue residual candidate."""

import argparse
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions
from audit_awake_native_block import evaluate_with_value_switches
from deepseek_output_aligned_memory import MODEL, ROOT, SOURCE, read, sha, torch, write
from train_awake_original_multilayer_dialogue_residual_20261120 import LAYERS, attach_adapters
from train_awake_replacement_replay import load_layer_pair, switch


def main(candidate_dir, output, ceval):
    if output.exists():
        raise FileExistsError(output)
    report = read(candidate_dir / 'result.json')
    sources = {
        SOURCE: sha(SOURCE),
        MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
        candidate_dir / 'result.json': sha(candidate_dir / 'result.json'),
        **{candidate_dir / f'layer-{index}-residuals.pt': sha(
            candidate_dir / f'layer-{index}-residuals.pt') for index in LAYERS},
        **{ceval / f'{subject}.parquet': sha(ceval / f'{subject}.parquet')
           for subject in CEVAL_SUBJECTS},
    }
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    switch(decoder, originals)
    adapters = attach_adapters(decoder)
    for index, group in adapters.items():
        path = candidate_dir / f'layer-{index}-residuals.pt'
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if (payload.get('format') != 'spora-original-multilayer-dialogue-residual-v1'
                or payload.get('layer') != index or payload.get('source_sha256') != sha(SOURCE)):
            raise ValueError(f'Invalid residual provenance for layer {index}')
        for name, module in group.items():
            module.load_state_dict({
                'base.weight': module.base.weight.detach().cpu(),
                'down': payload['state'][name]['down'],
                'up': payload['state'][name]['up'],
            }, strict=False)
            module.requires_grad_(False).eval()
    questions = list(ceval_questions(ceval, tokenizer))
    _, held_memory = history_cases(organism)
    changed = [(key, name, (earlier + 2) % 8, (current + 2) % 8)
               for key, name, earlier, current in HISTORY]
    _, alternate_memory = history_cases(organism, changed)
    result = evaluate_with_value_switches(
        decoder, tokenizer, held_memory, alternate_memory, questions,
        decoder.base.config.max_position_embeddings)
    expected = report['results']['trained']['summary']
    if result['summary'] != expected:
        raise ValueError(f'Reloaded summary differs: {result["summary"]} != {expected}')
    if any(sha(path) != digest for path, digest in sources.items()):
        raise ValueError('A source or candidate changed during reload audit')
    write(output, {
        'format': 'spora-original-multilayer-dialogue-residual-reload-v1',
        'candidate_dir': str(candidate_dir),
        'summary': result['summary'],
        'matches_training': True,
        'sources': {str(path): digest for path, digest in sources.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })
    print('Reload parity passed', result['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ceval', type=Path, required=True)
    args = parser.parse_args()
    if not args.ceval.is_dir() or not args.candidate_dir.is_dir():
        parser.error('Candidate and C-Eval paths must be directories')
    main(args.candidate_dir, args.output, args.ceval)
