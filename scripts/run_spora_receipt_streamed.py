"""Run an existing source plan with a host lookup table, leaving the frozen protocol intact."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_receipt_sources as study
from scripts import deepseek_spora_full_stream_loader as loader

audit, torch = study.audit, study.torch
OLD = ROOT/'runs/research/spora-number-worlds-v1-20261214'
MIB = 1024**2
CAP = 3560*MIB
V2_CHECKPOINT = '41be4e7e71cb8df6bdb2aad62b3abb7bf9d6df3bb0eb7a101885b8e6f8aea03e'
V2_SCRIPT = 'b46e476a602a8c62ee4a95b2f5bcc1af680527dba75e6a1b6fb8444f489a8f6e'


class HostLookup(torch.nn.Module):
    """Keep only the frozen table on the host. The remaining parameters stay on CUDA."""

    def __init__(self, embedding):
        super().__init__()
        if (embedding.weight.device.type != 'cpu' or embedding.weight.requires_grad
                or embedding.max_norm is not None):
            raise ValueError('Expected an immutable host embedding')
        self.register_buffer('weight', embedding.weight.detach())
        self.padding_idx = embedding.padding_idx

    def forward(self, inputs):
        hidden = torch.nn.functional.embedding(inputs.cpu(), self.weight, self.padding_idx)
        return hidden.to(inputs.device)


def load_model():
    audit.configure_cuda_reduction_precision()
    free, total = torch.cuda.mem_get_info()
    print('CUDA free MiB:', free//MIB, 'allocator limit MiB:', CAP//MIB, flush=True)
    if free < CAP+256*MIB:
        raise MemoryError('Insufficient headroom for staged run')
    torch.cuda.set_per_process_memory_fraction(CAP/total)
    model = loader.load_full_streamed(stage_embeddings=True)
    if model.config.tie_word_embeddings:
        raise ValueError('Expected independent input and output matrices')
    model.model.embed_tokens = HostLookup(model.model.embed_tokens)
    model.lm_head.to('cuda')
    if any(p.device.type != 'cuda' or p.dtype != torch.float16 or p.requires_grad for p in model.parameters()):
        raise ValueError('Unexpected backbone partition')
    torch.cuda.empty_cache()
    print('Loaded; allocated MiB:', torch.cuda.memory_allocated()//MIB, flush=True)
    return model.eval()


def reference(tok):
    old = audit.pinned_json(OLD/'result.json', study.worlds.V1_RESULT)
    binding, inputs = study.worlds.prepare(tok)
    study.worlds.check_design(old, binding, study.worlds.V1_RESULT)
    return inputs['missing'], audit.pinned_json(OLD/'missing.json', old['files']['missing'])


def manifest(plan_pin):
    return dict(plan=plan_pin, script=audit.sha(Path(__file__)), loader=audit.sha(Path(loader.__file__)),
                reference=study.worlds.V1_RESULT, table='cpu', backbone='cuda', dtype='float16', cap=CAP,
                allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))


def prefix(checkpoint, protocol, batches, pin=None):
    # Only the recorded v2 prefix is allowed to cross the allocator cap change.
    if pin == V2_CHECKPOINT:
        protocol = dict(protocol, script=V2_SCRIPT, cap=3300*MIB)
    files = checkpoint['files']
    if (checkpoint['protocol'] != protocol or not files or
            set(files) != set(list(batches)[:len(files)])):
        raise ValueError('Not a matching completed prefix')
    return files


def decode(model, tok, batch):
    # Release only inactive allocator segments; the live attention state is untouched.
    torch.cuda.empty_cache()
    calls = 0

    def recycle(_model, _inputs):
        nonlocal calls
        calls += 1
        if calls % 64 == 0:
            torch.cuda.empty_cache()

    hook = model.register_forward_pre_hook(recycle)
    try:
        return study.generate(model, tok, batch)
    finally:
        hook.remove()


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan', type=Path)
    cli.add_argument('pin')
    cli.add_argument('out', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--verify', metavar='RESULT_SHA256')
    mode.add_argument('--resume', nargs=2, metavar=('CHECKPOINT', 'SHA256'))
    cli.add_argument('--answers', action='store_true')
    args = cli.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(2)
    source = audit.pinned_json(args.plan, args.pin)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    bound, rows, prompts = study.prepare(tok, source['histories'])
    if bound != source['bindings'] or rows != source['rows']:
        raise ValueError('Frozen plan mismatch')
    check, expected = reference(tok)
    batches = {'reference': check}
    for arm, group in prompts.items():
        for start_row in range(0, len(group), bound['batch']):
            batches[f'{arm}-{start_row}'] = group[start_row:start_row+bound['batch']]
    protocol = manifest(args.pin)
    result = args.out/'result.json'
    prior = {}
    if args.resume:
        checkpoint = Path(args.resume[0])
        prior = prefix(audit.pinned_json(checkpoint, args.resume[1]), protocol, batches, args.resume[1])
    if args.verify:
        obj = audit.pinned_json(result, args.verify)
        if obj['protocol'] != protocol or set(obj['files']) != set(batches):
            raise ValueError('Unexpected run or batch selection')
    else:
        args.out.mkdir(exist_ok=False)
        model = None
    files, summaries = {}, {}
    for name, batch in batches.items():
        print(name, flush=True)
        path = args.out/(name+'.json')
        if args.verify:
            output = audit.pinned_json(path, obj['files'][name])
        elif name in prior:
            output = audit.pinned_json(checkpoint.parent/path.name, prior[name])
        else:
            if model is None:
                model = load_model()
                if prior and decode(model, tok, check)['sequences'] != expected:
                    raise ValueError('Restarted backbone diverged')
            output = decode(model, tok, batch)
        summaries[name] = study.verify_batch(tok, batch, output)
        if name == 'reference' and output['sequences'] != expected:
            raise ValueError('Full baseline replay diverged; stop before measuring new cases')
        if not args.verify:
            study.save(path, output)
        files[name] = audit.sha(path)
        if not args.verify:
            checkpoint_path = args.out/f'checkpoint-{len(files)}.json'
            study.save(checkpoint_path, dict(protocol=protocol, files=files, summary=summaries,
                                             resumed_from=args.resume[1] if args.resume else None))
            print('Checkpoint', len(files), audit.sha(checkpoint_path), flush=True)
        print('unfinished:', [i for i, r in enumerate(summaries[name]) if not r['ended']], flush=True)
        if args.answers and name != 'reference':
            for i, seq in enumerate(output['sequences'], int(name.split('-')[1])):
                parsed = study.receipt.split_output(tok, seq, True)
                print(i, parsed['ended'], parsed['status'], ' '.join(parsed['answer'].split()))
    if args.verify:
        if obj['summary'] != summaries or obj['files'] != files:
            raise ValueError('Changed generation')
        print('Verified reference parity, receipt inputs, prefill observations and stored generation.')
    else:
        audit.check_files()
        if (protocol != manifest(args.pin) or audit.sha(args.plan) != args.pin
                or study.prepare(tok, source['histories'])[0] != bound):
            raise ValueError('Changed sources')
        study.save(result, dict(protocol=protocol, files=files, summary=summaries,
                                resumed_from=args.resume[1] if args.resume else None, reused=len(prior),
                                seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated(),
                                reserved=torch.cuda.max_memory_reserved()))
        print('Result:', audit.sha(result))


if __name__ == '__main__':
    main()
