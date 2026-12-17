"""CPU-only, same-device first-step controls. Never a CUDA archive."""
import argparse
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import shutil
import time

from scripts import history_site_ablation as sites


def load_cpu(probe):
    from scripts.p114_real_pilot import sysmem
    physical, commit = sysmem()
    print('preload MiB', physical >> 20, commit >> 20, flush=True)
    probe.check_resources(physical, commit, shutil.disk_usage(os.environ['SystemRoot']).free)
    if physical < (2048 + 2048) * 1024**2:
        raise RuntimeError('Need 4 GiB free physical memory before CPU load')
    if tuple(map(probe.loader.sha, (probe.CHECKPOINT, probe.SELECTOR))) != probe.PINS:
        raise ValueError('Weight mismatch')
    chat = probe.runtime.load_structural_free_chat(
        checkpoint=probe.CHECKPOINT, base_loader=partial(probe.load_history_base, device='cpu'),
        device='cpu', torch_dtype='float16')
    chat.persist_structural_profile = False
    probe.runtime.attach_structural_selector(chat, probe.SELECTOR)
    chat.base.register_forward_pre_hook(probe.guard_forward)
    for module in (chat.base, chat.decoder, chat.organism, chat.structural_selector):
        module.eval().requires_grad_(False)
        if any(p.device.type != 'cpu' for p in module.parameters()):
            raise ValueError('Expected CPU weights')
    return chat


def pair(score, chat, cases, boundary, reverse):
    probe = score.probe
    order = -1 if reverse else 1
    question = cases[0]['question']
    if len(cases) != 2 or question != cases[1]['question']:
        raise ValueError('Expected matched questions')
    off, _ = probe.capture(chat, question, {}, [], limit=1)
    off['prediction'] = None
    rows = {mask: [None, None] for mask in sites.MASKS}
    previous = {}
    for i in range(2)[::order]:
        args, expected, prediction = probe.prepare(chat, cases[i])
        ref, _ = probe.capture(chat, question, args, expected, limit=1)
        ref.update(prediction=prediction, expected=cases[i]['expected'])
        if len(ref['sites']) != 2:
            raise ValueError('Missing CPU reference sites')
        for mask in tuple(rows)[::order]:
            with sites.intervene(chat.decoder, mask):
                trace, (p, _) = probe.capture(chat, question, args, expected, limit=1)
            first = trace['tokens'][0]
            trace.update(prediction=prediction, boundary=dict(
                **sites.boundary_stats(p, boundary, first), greedy=first, tied_top=int((p == p[first]).sum())))
            sites.check_trace(mask, trace, ref, off)
            score.verify_boundary(trace, boundary)
            rows[mask][i] = trace
            if mask in previous:
                rows[mask][0]['first_tv'] = 0.
                rows[mask][1]['first_tv'] = float((p - previous.pop(mask)).abs().sum() / 2)
            else:
                previous[mask] = p
        restored, _ = probe.capture(chat, question, args, expected, limit=1)
        sites.check_step(ref, prediction, restored)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--resume', action='store_true')
    opts = parser.parse_args()
    progress = Path(str(opts.output) + '.partial')
    if opts.output.exists() or progress.exists() != opts.resume:
        raise ValueError('Check output and resume paths')
    start = time.perf_counter()
    import torch
    if torch.version.cuda is not None:
        raise RuntimeError('Use the CPU-only torch build')
    torch.set_num_threads(2)
    from scripts import score_spora_history_intervention as score
    from scripts import history_row_loader, deepseek_pooled_address
    from scripts.p114_real_pilot import sysmem
    probe = score.probe
    tok = score.verified_tokenizer()
    boundary, = tok.encode('</think>', add_special_tokens=False)
    del tok
    cases = list(probe.crossed_cases())[:16 if opts.full else 2]
    plan = [('cpu', j) for j in range(0, len(cases), 2)[::-1 if opts.reverse else 1]]
    modules = (probe, score, probe.runtime, history_row_loader, deepseek_pooled_address,
               probe.loader, sites)
    meta = dict(protocol='cpu-sites-v1', reverse=opts.reverse, torch=torch.__version__,
                base=probe.loader.WEIGHT_SHA, pins=probe.PINS, boundary=boundary,
                source=[sha256(Path(f).read_bytes()).hexdigest()
                        for f in [__file__, *(m.__file__ for m in modules)]])
    protocol = sites.signature([meta, cases])
    state = sites.restore(progress, protocol, plan) if opts.resume else dict(protocol=protocol, pairs=[])
    if len(state['pairs']) < len(plan):
        chat = load_cpu(probe)
        if chat.tokenizer.encode('</think>', add_special_tokens=False) != [boundary]:
            raise ValueError('Boundary mismatch')
        with torch.inference_mode():
            for mask, j in plan[len(state['pairs']):]:
                result = pair(score, chat, cases[j:j+2], boundary, opts.reverse)
                rows = [{k: v[i] for k, v in result.items()} for i in range(2)]
                state['pairs'].append(dict(mask=mask, start=j, rows=rows))
                sites.save_progress(progress, state)
                print('pair', j // 2, 'seconds', round(time.perf_counter() - start, 2),
                      'free MiB', [x >> 20 for x in sysmem()], flush=True)
    ordered = sorted(state['pairs'], key=lambda p: p['start'])
    rows = {k: [r[k] for item in ordered for r in item['rows']] for k in sites.MASKS}
    sites.publish_result(opts.output, progress, dict(meta, rows=rows, digest=protocol))


if __name__ == '__main__':
    main()
