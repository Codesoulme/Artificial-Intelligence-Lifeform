"""Move a SPORA individual and memory reader onto a Qwen2-compatible base."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.integrated_checkpoint import _digest, save_integrated
from spora.integrated_open_base import NativeSPORAMemoryReader
from spora.memory_reply import MemoryReplyAdapter
from spora.memory_output import MemoryOutputAdapter
from spora.state_codec import restore


FORMATS = {
    'spora-integrated-open-base-v2',
    'spora-integrated-open-base-v3',
    'spora-integrated-open-base-v4',
}


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def load_source(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (
        not isinstance(payload, dict)
        or set(payload) != {'metadata', 'tensors', 'integrity_sha256'}
        or not isinstance(payload['metadata'], dict)
        or payload['metadata'].get('format') not in FORMATS
        or not isinstance(payload['tensors'], dict)
    ):
        raise ValueError('Invalid SPORA source checkpoint')
    if _digest(payload['metadata'], payload['tensors']) != payload['integrity_sha256']:
        raise ValueError('SPORA source checkpoint integrity mismatch')
    return payload


def migrate(source, output, base_dir):
    source = Path(source)
    output = Path(output)
    base_dir = Path(base_dir)
    protected = {
        base_dir / name
        for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json')
    }
    if output.resolve() in {path.resolve() for path in protected}:
        raise ValueError('Output overlaps the Qwen base')
    payload = load_source(source)
    metadata = payload['metadata']
    tensors = payload['tensors']
    if metadata.get('output_adapter') is None:
        raise ValueError('A memory output adapter is required')
    reader_config = metadata.get('reader')
    if not isinstance(reader_config, dict) or reader_config.get('kind') != 'native-spora-delta-site':
        raise ValueError('A native SPORA memory reader is required')

    individual = {
        key[len('individual/'):]: value
        for key, value in tensors.items()
        if key.startswith('individual/')
    }
    organism, state = restore(metadata['individual_schema'], individual, 'cpu')
    reader = NativeSPORAMemoryReader(
        reader_config['hidden_width'],
        reader_config['memory_width'],
        reader_config['strength'],
    )
    reader.load_state_dict({
        key[len('reader/'):]: value
        for key, value in tensors.items()
        if key.startswith('reader/')
    }, strict=True)
    output_config = metadata['output_adapter']
    if output_config.get('format') == MemoryReplyAdapter.format:
        output_adapter = MemoryReplyAdapter(**{
            key: value
            for key, value in output_config.items()
            if key != 'format'
        })
    elif set(output_config) == {
        'value_count',
        'vocab_size',
        'rank',
        'max_scale',
    }:
        output_adapter = MemoryOutputAdapter(**output_config)
    else:
        raise ValueError('Unsupported memory output adapter')
    output_adapter.load_state_dict({
        key[len('output/'):]: value
        for key, value in tensors.items()
        if key.startswith('output/')
    }, strict=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    save_integrated(
        output,
        organism,
        state,
        reader,
        base_dir,
        tuple(reader_config['layers']),
        output_adapter=output_adapter,
    )
    result = {
        'format': 'spora-qwen-memory-migration-v1',
        'source_checkpoint': str(source),
        'source_sha256': digest(source),
        'base_dir': str(base_dir),
        'base_sha256': digest(base_dir / 'model.safetensors'),
        'output_checkpoint': str(output),
        'output_sha256': digest(output),
        'memory_layers': list(reader_config['layers']),
        'memory_width': reader_config['memory_width'],
        'output_adapter_type': type(output_adapter).__name__,
        'dropped': {
            'residuals': metadata.get('residuals', []),
            'position_table_max_position': metadata.get('position_table_max_position'),
            'gelu_gate_layers': metadata.get('gelu_gate_layers', []),
            'feedforward_fractions': metadata.get('feedforward_fractions', {}),
        },
    }
    (output.parent / 'migration.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return result


def main(args):
    if args.output.exists():
        raise FileExistsError('Preserve the previous migration checkpoint')
    print(json.dumps(
        migrate(args.source, args.output, args.base_dir),
        ensure_ascii=False,
    ), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('base_dir', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
