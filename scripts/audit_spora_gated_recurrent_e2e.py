"""End-to-end exploratory parent/zero-gate/nonzero-gate greedy comparison."""
import sys
sys.dont_write_bytecode = True

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import time

import torch
from scripts.train_spora_evidence_axes import ROOT, digest
from scripts.spora_version_chat import base, local_model
from transformers.cache_utils import DynamicCache
from spora.research_recurrent_attention import RECURRENT_UPDATE_RULES
from spora.research_recurrent_decode import AttentionReplacement, replace
from spora.research_gated_recurrent_attention import GatedRecurrentAttention


PROMPTS = ('你好，请用一句中文介绍你自己。', '小明先选了茶，后来改成牛奶。他最后选择了什么？')
STEPS = 12


def construct(model, directories, checkpoint_digest):
    wrappers = []
    for directory in directories:
        path = directory / 'attention.pt'
        comparison = json.loads((directory / 'comparison.json').read_text(encoding='utf-8'))
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if (digest(path) != comparison['candidate_sha256'] or saved['checkpoint_sha256'] != checkpoint_digest
                or saved['layer'] != comparison['layer'] or saved['block'] != comparison['block']):
            raise ValueError('Attention artifact provenance mismatch')
        index = saved['layer']
        block = model.model.layers[index].base
        source = block.self_attn
        rule, history = saved.get('update_rule', 'sum'), saved.get('history_projection', 'rotary')
        if rule != comparison.get('update_rule', 'sum') or history != comparison.get('history_projection', 'rotary'):
            raise ValueError('Attention artifact settings mismatch')
        core = RECURRENT_UPDATE_RULES[rule](source.sizes[0] // source.head_dim, source.head_dim, block=saved['block'])
        core.load_state_dict(saved['core'], strict=True)
        core.to(model.device).eval().requires_grad_(False)
        branch = AttentionReplacement(source, core, history_projection=history).eval()
        wrappers.append((index, block, GatedRecurrentAttention(source, branch, model.config).eval()))
    if [i for i, _, _ in wrappers] != [19, 22]:
        raise ValueError('Unexpected controlled layers')
    return wrappers


@contextmanager
def installed(wrappers, mode, gate):
    with ExitStack() as stack:
        if mode != 'parent':
            for _, block, wrapper in wrappers:
                with torch.no_grad():
                    wrapper.gate.fill_(gate)
                stack.enter_context(replace(block, wrapper))
                # Inputs are tokenized singly without padding and used as an append-only stream.
                stack.enter_context(wrapper.session(unmasked_is_unpadded_causal=True))
        yield


@torch.inference_mode()
def run(model, ids, wrappers, mode, gate, forced=None):
    cache = DynamicCache(config=model.config)
    generated, logits = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    with installed(wrappers, mode, gate):
        current = ids
        for index in range(STEPS):
            out = model(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
            scores = out.logits[:, -1, :].float().cpu()
            if not bool(torch.isfinite(scores).all()):
                raise ValueError('Nonfinite model logits')
            logits.append(scores)
            token = int(scores.argmax(dim=-1)) if forced is None else forced[index]
            generated.append(token)
            current = torch.tensor([[token]], device=model.device)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        parent_cache_bytes = sum(t.untyped_storage().nbytes() for layer in cache.layers
                                 for t in (layer.keys, layer.values) if isinstance(t, torch.Tensor))
        side_cache_bytes = 0
        if mode != 'parent':
            for _, _, wrapper in wrappers:
                side = wrapper._session['side_cache']
                for layer in side.layers:
                    state = getattr(layer, 'state', None)
                    if state is not None:
                        side_cache_bytes += sum(t.untyped_storage().nbytes() for t in state.tensors())
        resources = {'seconds': elapsed, 'baseline_allocated_bytes': before,
                     'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                     'parent_cache_bytes': parent_cache_bytes, 'side_cache_bytes': side_cache_bytes}
    return {'tokens': generated, 'logits': torch.cat(logits), 'resources': resources}


def comparison(parent, other):
    p, q = parent['logits'], other['logits']
    return {'logits_exact': torch.equal(p, q), 'logits_max_abs': float((p - q).abs().max()),
            'top1_equal_steps': int((p.argmax(-1) == q.argmax(-1)).sum()),
            'steps': len(p)}


def main(output):
    started = time.perf_counter()
    root = (ROOT / 'runs/research').resolve()
    output = output.resolve()
    if output == root or output.exists() or not output.is_relative_to(root):
        raise ValueError('Output must be a new directory under runs/research')
    reference = json.loads((root / 'axes-backbone-candidate-150-v1/result.json').read_text(encoding='utf-8'))
    settings = reference['settings']['reference_settings']
    checkpoint, layers = Path(settings['checkpoint']), [Path(x) for x in settings['layers']]
    source_paths = [checkpoint, *(p / 'attention.pt' for p in layers)]
    if any(digest(path) != reference['source_sha256'][str(path)] for path in source_paths):
        raise ValueError('Source artifact hash differs from previous candidate')
    torch.set_num_threads(2)
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    records = []
    with local_model([checkpoint, *layers], attention_mode='parent') as model:
        model.eval().requires_grad_(False)
        wrappers = construct(model, layers, digest(checkpoint))
        for prompt in PROMPTS:
            prompt_ids = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True,
                                                        add_generation_prompt=True)
            ids = torch.tensor([prompt_ids], device=model.device)
            parent = run(model, ids, wrappers, 'parent', 0.)
            zero = run(model, ids, wrappers, 'wrapped', 0., forced=parent['tokens'])
            mixed_forced = run(model, ids, wrappers, 'wrapped', .05, forced=parent['tokens'])
            mixed_free = run(model, ids, wrappers, 'wrapped', .05)
            records.append({'prompt': prompt, 'input_tokens': prompt_ids,
                            'parent_tokens': parent['tokens'], 'parent_text': tokenizer.decode(parent['tokens']),
                            'zero_parent': comparison(parent, zero),
                            'mixed_forced_parent': comparison(parent, mixed_forced),
                            'mixed_free_tokens': mixed_free['tokens'],
                            'mixed_free_text': tokenizer.decode(mixed_free['tokens']),
                            'resources': {k: v['resources'] for k, v in
                                          [('parent', parent), ('zero', zero), ('mixed_forced', mixed_forced),
                                           ('mixed_free', mixed_free)]}})
            print(f'Completed end-to-end prompt {len(records)}/{len(PROMPTS)}', flush=True)
    output.mkdir(parents=True, exist_ok=False)
    result = {'scope': 'Exploratory cached greedy decode; two prompts, two layers; no personal memory evaluation.',
              'gate': .05, 'steps': STEPS, 'source_sha256': {str(p): digest(p) for p in source_paths},
              'script_sha256': digest(Path(__file__).resolve()),
              'wrapper_sha256': digest(ROOT / 'spora/research_gated_recurrent_attention.py'),
              'wall_seconds': time.perf_counter() - started, 'records': records}
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
