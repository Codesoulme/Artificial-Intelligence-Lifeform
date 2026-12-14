"""Isolated real-checkpoint attention probe; writes only a new research result."""
import sys
sys.dont_write_bytecode = True

import argparse
import json
from pathlib import Path
import time

import torch

from scripts.train_spora_evidence_axes import ROOT, digest
from scripts.spora_version_chat import local_model
from transformers.cache_utils import DynamicCache
from spora.research_recurrent_attention import RECURRENT_UPDATE_RULES
from spora.research_recurrent_decode import AttentionReplacement
from spora.research_gated_recurrent_attention import GatedRecurrentAttention


def main(output):
    start_time = time.perf_counter()
    output = output.resolve()
    research = (ROOT / 'runs/research').resolve()
    if output.exists() or output == research or not output.is_relative_to(research):
        raise ValueError('Provide a new directory under runs/research')
    ref = json.loads((research / 'axes-backbone-candidate-150-v1/result.json').read_text(encoding='utf-8'))
    settings = ref['settings']['reference_settings']
    checkpoint = Path(settings['checkpoint'])
    layers = [Path(x) for x in settings['layers']]
    weight = layers[0] / 'attention.pt'
    if digest(checkpoint) != ref['source_sha256'][str(checkpoint)] or digest(weight) != ref['source_sha256'][str(weight)]:
        raise ValueError('Checkpoint or recurrent weights differ from prior candidate')
    saved = torch.load(weight, map_location='cpu', weights_only=True)
    if saved['layer'] != 19 or saved['checkpoint_sha256'] != digest(checkpoint):
        raise ValueError('Incorrect layer or parent provenance')
    torch.set_num_threads(2)
    torch.manual_seed(57231)
    torch.cuda.reset_peak_memory_stats()
    with local_model([checkpoint, *layers], attention_mode='parent') as model:
        model.eval().requires_grad_(False)
        parent = model.model.layers[19].base.self_attn
        core = RECURRENT_UPDATE_RULES[saved.get('update_rule', 'sum')](
            parent.sizes[0] // parent.head_dim, parent.head_dim, block=saved['block'])
        core.load_state_dict(saved['core'], strict=True)
        core.to(model.device).eval()
        recurrent = AttentionReplacement(parent, core, history_projection=saved.get('history_projection', 'rotary')).eval()
        wrapped = GatedRecurrentAttention(parent, recurrent, model.config).eval()
        # Synthetic hidden states isolate this attention layer, not end-to-end language behavior.
        hidden = torch.randn(1, 40, model.config.hidden_size, device=model.device, dtype=parent.qkv.weight.dtype)

        def inputs(begin, end):
            pos = torch.arange(begin, end, device=model.device)
            hidden_part = hidden[:, begin:end]
            rope = model.model.rotary_emb(hidden_part, pos.unsqueeze(0))
            mask = (torch.arange(end, device=model.device)[None, :] <= pos[:, None])[None, None]
            return dict(hidden_states=hidden_part, position_embeddings=rope, attention_mask=mask,
                        position_ids=pos.unsqueeze(0), cache_position=pos)

        def cached(module):
            cache = DynamicCache(config=model.config)
            return torch.cat([module(past_key_values=cache, **inputs(a, b))[0]
                              for a, b in ((0, 16), (16, 27), (27, 40))], dim=1)

        with torch.no_grad():
            baseline_full = parent(past_key_values=None, **inputs(0, 40))[0]
            zero_full = wrapped(past_key_values=None, **inputs(0, 40))[0]
            baseline_cache = cached(parent)
            with wrapped.session():
                zero_cache = cached(wrapped)
            wrapped.gate.fill_(0.25)
            mixed_full = wrapped(past_key_values=None, **inputs(0, 40))[0]
            with wrapped.session():
                mixed_cache = cached(wrapped)
            with wrapped.session():
                mixed_reset = cached(wrapped)
            changed_gate_rejected = False
            with wrapped.session():
                cache = DynamicCache(config=model.config)
                wrapped(past_key_values=cache, **inputs(0, 16))
                wrapped.gate.fill_(0.30)
                try:
                    wrapped(past_key_values=cache, **inputs(16, 27))
                except ValueError as exc:
                    changed_gate_rejected = 'gate changed' in str(exc)
            missing_mask_rejected = False
            invalid_mask_rejected = False
            poisoned_session_rejected = False
            with wrapped.session():
                cache = DynamicCache(config=model.config)
                bad = inputs(0, 16)
                bad['attention_mask'] = None
                try:
                    wrapped(past_key_values=cache, **bad)
                except ValueError as exc:
                    missing_mask_rejected = 'no padding' in str(exc) and cache.get_seq_length(19) == 0
                try:
                    wrapped(past_key_values=cache, **inputs(0, 16))
                except RuntimeError as exc:
                    poisoned_session_rejected = 'healthy explicit session' in str(exc)
            with wrapped.session():
                cache = DynamicCache(config=model.config)
                bad = inputs(0, 16)
                bad['attention_mask'] = torch.ones_like(bad['attention_mask'])
                try:
                    wrapped(past_key_values=cache, **bad)
                except ValueError as exc:
                    invalid_mask_rejected = 'mask' in str(exc) and cache.get_seq_length(19) == 0
            wrapped.gate.zero_()
        gate_probe = wrapped(past_key_values=None, **inputs(0, 40))[0]
        gate_probe.float().square().mean().backward()
        core_grad = [p.grad for p in core.parameters() if p.grad is not None]
        result = {
            'scope': 'Single actual attention layer with synthetic hidden input, not end-to-end model validation.',
            'checkpoint_sha256': digest(checkpoint), 'recurrent_sha256': digest(weight),
            'wrapper_sha256': digest(ROOT / 'spora/research_gated_recurrent_attention.py'),
            'script_sha256': digest(Path(__file__).resolve()), 'layer': 19, 'tokens': 40,
            'dtype': str(hidden.dtype), 'device': str(hidden.device),
            'zero_full_exact': torch.equal(baseline_full, zero_full),
            'zero_cached_exact': torch.equal(baseline_cache, zero_cache),
            'parent_full_cached_max_abs': float((baseline_full - baseline_cache).abs().max()),
            'mixed_full_cached_max_abs': float((mixed_full - mixed_cache).abs().max()),
            'mixed_reset_max_abs': float((mixed_cache - mixed_reset).abs().max()),
            'mixed_parent_max_abs': float((mixed_full - baseline_full).abs().max()),
            'changed_gate_rejected': changed_gate_rejected,
            'missing_mask_rejected_before_parent_update': missing_mask_rejected,
            'invalid_mask_rejected_before_parent_update': invalid_mask_rejected,
            'poisoned_session_rejected': poisoned_session_rejected,
            'gate_gradient': float(wrapped.gate.grad),
            'core_max_gradient_at_zero': max((float(g.abs().max()) for g in core_grad), default=None),
            'all_outputs_finite': all(bool(torch.isfinite(x).all()) for x in
                                      (baseline_full, baseline_cache, zero_full, zero_cache, mixed_full, mixed_cache)),
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'wall_seconds': time.perf_counter() - start_time,
        }
    output.mkdir(parents=True, exist_ok=False)
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
