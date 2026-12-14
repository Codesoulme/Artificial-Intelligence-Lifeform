"""Review an internal FFN residual on an untouched conversation holdout."""

import argparse
import time
from pathlib import Path

from deepseek_output_aligned_memory import MODEL, torch, write
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated
from spora.research_lowrank_residual import ZeroInitLowRankLinear
from audit_awake_reasoning_residual_holdout_20261121 import DATA, load_scenarios, run_dialogue


SOURCE = Path('runs/qwen-compatible-feedforward-memory-v1/integrated.pt')


def attach_candidate(decoder, candidate_dir, layer):
    path = candidate_dir / f'layer-{layer}-ffn-down-residual.pt'
    payload = torch.load(path, map_location='cpu', weights_only=True)
    module = decoder.base.model.layers[layer].layer.mlp
    adapter = ZeroInitLowRankLinear(module.down, payload['state']['down'].shape[0],
                                    parameter_dtype=torch.float32)
    adapter.down.data.copy_(payload['state']['down'])
    adapter.up.data.copy_(payload['state']['up'])
    module.down = adapter.requires_grad_(False).eval()


def main(candidate_dir, output, layer):
    if output.exists():
        raise FileExistsError(output)
    scenarios = load_scenarios()
    started = time.perf_counter()
    tokenizer = __import__('transformers').AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed()
    decoder, organism, state = load_integrated(SOURCE, base, MODEL)
    decoder.eval().requires_grad_(False)
    settings = (
        {'name': 'closed_64', 'reasoning': False, 'limit': 64},
        {'name': 'open_128', 'reasoning': True, 'limit': 128},
    )
    rows = []
    for variant in ('baseline', 'ffn_residual'):
        if variant == 'ffn_residual':
            attach_candidate(decoder, candidate_dir, layer)
        for setting in settings:
            for scenario_index, scenario in enumerate(scenarios):
                dialogue = run_dialogue(
                    decoder, tokenizer, scenario,
                    reasoning=setting['reasoning'], limit=setting['limit'],
                    seed=93217 + scenario_index * 100 + (1 if setting['reasoning'] else 0),
                )
                rows.append({'variant': variant, 'mode': setting['name'],
                             'scenario': scenario['name'], 'turns': dialogue})
                print(variant, setting['name'], scenario['name'],
                      [row['answer'] for row in dialogue], flush=True)
    write(output, {
        'format': 'spora-qwen-compatible-ffn-down-residual-holdout-v1',
        'source_checkpoint': str(SOURCE), 'candidate_dir': str(candidate_dir),
        'data': str(DATA), 'layer': layer, 'rows': rows,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'Manual-review holdout; no automatic semantic score is assigned.',
            'This report does not establish general open-domain chat quality.',
        ],
    })
    print('Holdout report written', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=5)
    args = parser.parse_args()
    if not args.candidate_dir.is_dir():
        parser.error('Candidate directory must exist')
    main(args.candidate_dir, args.output, args.layer)
