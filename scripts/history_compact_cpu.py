"""Single-process CPU split probe with eight more streamed MLPs and an archived control."""
from hashlib import sha256
import json
from unittest.mock import patch

from scripts import history_preflight as checks
from scripts import history_site_ablation as sites


LAYERS = tuple(i for i in range(28) if i not in (5, 17))
REFERENCE = 'e0578b64b0d696efa46ccd871392871511546c50a37a2732ae3675f4cfe22af4'


def check(stage, extra):
    sample = {k: v // checks.MIB for k, v in checks.snapshot().items()}
    print(stage, 'MiB', sample, flush=True)
    limits = dict(physical_free=2048 + extra, commit_free=1024 + extra, disk_free=2048)
    failed = [k for k, v in limits.items() if sample[k] < v]
    if failed:
        raise RuntimeError('Compact CPU headroom: ' + ', '.join(failed))


def load(probe):
    from scripts import history_row_loader as rows
    if rows.torch.version.cuda is not None or rows.torch.get_num_threads() != 1:
        raise RuntimeError('Expected single-thread CPU-only torch')
    if tuple(map(probe.loader.sha, (probe.CHECKPOINT, probe.SELECTOR))) != probe.PINS:
        raise ValueError('Weight mismatch')

    def base_loader():
        # Keep the original loader source intact for the pinned CPU/GPU archives.
        check('base', 1216)
        with patch.object(rows, 'STREAM_LAYERS', LAYERS):
            base = rows.load_history_base(device='cpu')
        resident = sum(p.numel() * p.element_size() for p in base.parameters())
        if resident > 897 * checks.MIB or sum(isinstance(m, rows.StreamLinear) for m in base.modules()) != 78:
            raise ValueError('Unexpected CPU weight layout')
        check('base loaded', 192)
        return base

    check('preload', 1280)
    chat = probe.runtime.load_structural_free_chat(
        checkpoint=probe.CHECKPOINT, base_loader=base_loader, device='cpu', torch_dtype='float16')
    chat.persist_structural_profile = False
    probe.runtime.attach_structural_selector(chat, probe.SELECTOR)
    chat.base.register_forward_pre_hook(probe.guard_forward)
    for module in (chat.base, chat.decoder, chat.organism, chat.structural_selector):
        module.eval().requires_grad_(False)
        if any(p.device.type != 'cpu' for p in module.parameters()):
            raise ValueError('Expected CPU weights')
    check('integrated', 128)
    with rows.torch.no_grad():
        verify_control(probe, chat)
    check('control passed', 0)
    return chat


def verify_control(probe, chat):
    data = (probe.ROOT / 'history-sites-cpu-full-20261217-a.json').read_bytes()
    if sha256(data).hexdigest() != REFERENCE:
        raise ValueError('Unexpected CPU reference')
    rows = json.loads(data)['rows']
    case = next(iter(probe.crossed_cases()))
    args, expected, prediction = probe.prepare(chat, case)
    for mask in ('off', 'both'):
        with sites.intervene(chat.decoder, mask):
            trace, _ = probe.capture(chat, case['question'], args, expected, limit=1)
        sites.check_step(rows[mask][0], prediction, trace)
        print('matched', mask, trace['logits'], flush=True)
