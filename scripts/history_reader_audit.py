"""Compare the pinned reader snapshots, not the behavior of entire models."""
import json
from pathlib import Path

import torch

from spora.integrated_checkpoint import _digest, _file_sha256
from spora.integrated_open_base import NativeSPORAMemoryReader


RUNS = Path(__file__).resolve().parents[1] / 'runs'
BASE = '58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945'
TRAIN = RUNS / 'deepseek-semantic-value-balanced-20261110'
REPORT = '479e4133ce1d01ba3d47cb4fc1a74a7e985c31b1c75d7a0f27cf85ee176715e7'
ADAPTER = '9ae4f34c1de9cbc84ba54f3e75e6279d21f55297493ec6786b274750e08ecf6c'
SNAPSHOTS = (
    ('deepseek-temporal-intent-router-native-spora-site-20261110/historical-individual.pt',
     'bf5f036bbadac54bb03314d66400bab6ce02caccf5559fe36b19d6f66454a4db'),
    ('deepseek-spora-memory-output-integrated-v5-20261111/individual-with-output-adapter.pt',
     'b2bd6b4e92e07f5c18140702246c4db628a4415f6ce875a842f770fd385b2716'),
    ('research/deepseek-spora-structural-functional-v1/integrated.pt',
     '65559b1a9b1b772279b90b9efaf7e0bf411fc67527e4250b6861ff20924213d2'),
    ('research/deepseek-spora-structural-reply-output-v2/integrated.pt',
     '0efc4a94d9aebf198fcb0098c7b9bbaca2f968feab452d1b75f4133303487d83'),
)
CONFIG = dict(hidden_width=1536, memory_width=90, strength=0.5,
              layers=[5, 17], kind='native-spora-delta-site')


def checked(path, pin):
    if _file_sha256(path) != pin:
        raise ValueError(f'File changed: {path.name}')
    return path


def reader_state(payload):
    meta, tensors = payload['metadata'], payload['tensors']
    if _digest(meta, tensors) != payload['integrity_sha256']:
        raise ValueError('Checkpoint integrity mismatch')
    if meta['base_sha256'] != BASE or meta['reader'] != CONFIG:
        raise ValueError('Reader configuration or base mismatch')
    return {k.removeprefix('reader/'): v for k, v in tensors.items() if k.startswith('reader/')}


def compare(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError('Reader names differ')
    for name, value in expected.items():
        if actual[name].dtype != value.dtype or not torch.equal(actual[name], value):
            raise ValueError(f'Reader tensor mismatch: {name}')


def verify_transfer(state, legacy):
    # Only these four fields per site are defined by initialize_from_legacy.
    for i in range(2):
        prefix = f'native_sites.{i}.'
        fields = {'read_out.weight': legacy[f'out.{i}.weight'],
                  'read_gate.bias': legacy['gate'][i].expand_as(state[prefix + 'read_gate.bias']),
                  'read_out.bias': torch.zeros_like(state[prefix + 'read_out.bias']),
                  'read_gate.weight': torch.zeros_like(state[prefix + 'read_gate.weight'])}
        compare({k: state[prefix + k] for k in fields}, fields)


def audit():
    report = json.loads(checked(TRAIN / 'result.json', REPORT).read_text(encoding='utf-8'))
    if report['weight_sha256'] != BASE or report['adapter_sha256'] != ADAPTER:
        raise ValueError('Training report mismatch')
    legacy = torch.load(checked(TRAIN / 'adapter.pt', ADAPTER), map_location='cpu',
                        weights_only=True, mmap=True)['state']
    reference = None
    for name, pin in SNAPSHOTS:
        state = reader_state(torch.load(checked(RUNS / name, pin), map_location='cpu',
                                        weights_only=True, mmap=True))
        if reference is None:
            reader = NativeSPORAMemoryReader(CONFIG['hidden_width'], CONFIG['memory_width'],
                                             CONFIG['strength'])
            reader.load_state_dict(state, strict=True)
            reference = reader.state_dict()
            verify_transfer(state, legacy)
        compare(state, reference)
        del state
    return dict(snapshots=len(SNAPSHOTS), tensors=len(reference),
                reader_sha256=_digest(CONFIG, reference), steps=report['steps'],
                primary_value_counts=report['primary_value_counts'])


if __name__ == '__main__':
    print(json.dumps(audit()))
