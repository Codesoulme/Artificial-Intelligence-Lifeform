"""Compare identical write heads on original and migrated DeepSeek layers."""

import argparse
from pathlib import Path
import time

from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from spora.language_training import atomic_save
from spora_natural_write_pairs import SCENES, contrast_cases
from train_awake_fused_state_reader_20261121 import configure_fused_state
from train_spora_open_vocab_natural_write import (NaturalWriteHead, TRAIN_SEED, cutoff_from_calibration,
                                                 encode, evaluate, prior_cases, score, train)


def run_condition(model, tokenizer, cases, initial, label, output):
    corpora = {split: encode(model, tokenizer, group, f'{label}/{split}') for split, group in cases.items()}
    head = NaturalWriteHead(model.config.hidden_size).to(model.device)
    head.load_state_dict(initial, strict=True)
    loss = train(head, corpora['train'])
    predictions = {split: score(head.eval(), inputs) for split, inputs in corpora.items()}
    cutoff = cutoff_from_calibration(cases['calibration'], predictions['calibration'])
    metrics, fixed, rows = {}, {}, {}
    for split, group in cases.items():
        metrics[split], rows[split] = evaluate(group, predictions[split], cutoff)
        fixed[split], _ = evaluate(group, predictions[split], .5)
    path = output / f'{label}.pt'
    atomic_save(dict(state={key: value.detach().cpu() for key, value in head.state_dict().items()},
                     cutoff=cutoff, width=model.config.hidden_size), path)
    result = dict(calibrated=metrics, fixed=fixed, loss=loss, cutoff=cutoff, rows=rows, sha256=sha(path))
    write(output / f'{label}.json', result)
    print(label, 'held at 0.50:', fixed['held'], flush=True)
    return result


def main(output):
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

    started = time.perf_counter()
    inputs = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json')
    sources = {str(path): sha(path) for path in inputs}
    cases = {split: contrast_cases(split) for split in SCENES}
    cases['prior'] = prior_cases()
    output.mkdir(parents=True, exist_ok=False)
    decoder, tokenizer, originals, _, _, _ = load_layer_pair()
    tokenizer.padding_side = 'right'
    model = decoder.base
    torch.manual_seed(TRAIN_SEED)
    initial = NaturalWriteHead(model.config.hidden_size).state_dict()
    layers = model.model.layers
    wrapped = {i: layers[i] for i in decoder.layer_indices}
    for i, layer in originals.items():
        layers[i] = layer
    for i, wrapper in wrapped.items():
        layers[i] = wrapper.layer
    if any(type(layer) is not Qwen2DecoderLayer for layer in layers):
        raise ValueError('Original condition contains modified decoder layers')
    original = run_condition(model, tokenizer, cases, initial, 'original', output)
    for i, wrapper in wrapped.items():
        layers[i] = wrapper
    configure_fused_state(decoder, originals, .05)
    migrated = run_condition(model, tokenizer, cases, initial, 'migrated', output)
    if {str(path): sha(path) for path in inputs} != sources:
        raise ValueError('Protected source changed')
    comparison = {label: {key: value for key, value in result.items() if key != 'rows'}
                  for label, result in (('original', original), ('migrated', migrated))}
    write(output / 'result.json', dict(comparison=comparison, sources=sources,
                                       seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
