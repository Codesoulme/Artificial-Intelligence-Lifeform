"""One local, reversible contrastive trial on synthetic clock continuations only."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import random
import time

from scripts import audit_spora_receipt_pairs as trial

cfg, torch, audit, study = trial.CONFIG, trial.torch, trial.audit, trial.study


@contextmanager
def attach(model):
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('Expected a frozen parent')
    attn = model.model.layers[cfg['layer']].self_attn
    originals = {key: getattr(attn, key) for key in cfg['projections']}
    try:
        params = {}
        for name, base in originals.items():
            layer = trial.residual.ZeroInitLowRankLinear(base, cfg['rank'], alpha=cfg['alpha'],
                                                       parameter_dtype=torch.float32)
            setattr(attn, name, layer.eval())
            params.update({name+'.down': layer.down, name+'.up': layer.up})
        if set(params.values()) != {p for p in model.parameters() if p.requires_grad}:
            raise ValueError('Unexpected trainable parameter')
        yield params
    finally:
        for name, base in originals.items():
            setattr(attn, name, base)


def scores(model, example):
    prefix, pair = example
    targets = torch.tensor(pair, device=model.device)
    ids = torch.tensor([prefix+x[:-1] for x in pair], device=model.device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=targets.shape[1]).logits
    logp = logits.float().log_softmax(-1)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(-1)


def objective(current, parent):
    delta = current-parent
    return torch.nn.functional.softplus(cfg['beta']*(delta[1]-delta[0]))


def backward(params, loss):
    if not torch.isfinite(loss):
        raise ValueError('Invalid loss')
    loss.backward()
    if any(p.grad is None for p in params.values()):
        raise ValueError('No derivative')
    norm = torch.nn.utils.clip_grad_norm_(params.values(), cfg['clip'], error_if_nonfinite=True)
    if not norm.item() > 0:
        raise ValueError('Vanishing gradient')
    return norm.item()


def restore(params, path, pin):
    if audit.sha(path) != pin:
        raise ValueError('Changed adapter')
    state = torch.load(path, weights_only=True, map_location='cpu')
    if (state.keys() != params.keys() or any(x.shape != params[k].shape or x.dtype != torch.float32
                                             or not torch.isfinite(x).all() for k, x in state.items())):
        raise ValueError('Wrong residual tensors')
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)


@torch.no_grad()
def evaluate(model, examples):
    values = torch.stack([scores(model, e) for e in examples])
    if not torch.isfinite(values).all():
        raise ValueError('Invalid clock score')
    return values


def preflight(model, examples, parent, folder):
    path = folder/'zero.pt'
    with attach(model) as params:
        if not torch.equal(evaluate(model, examples), parent):
            raise ValueError('Nonzero initial change')
        current = scores(model, examples[0])
        current.retain_grad()
        norm = backward(params, objective(current, parent[0]))
        if not current.grad[0] < 0 < current.grad[1]:
            raise ValueError('Wrong sign')
        torch.save({k: p.detach().cpu() for k, p in params.items()}, path)
        pin = audit.sha(path)
        count = sum(p.numel() for p in params.values())
    if not torch.equal(evaluate(model, examples[:1]), parent[:1]):
        raise ValueError('Initial unload mismatch')
    with attach(model) as params:
        restore(params, path, pin)
        if not torch.equal(evaluate(model, examples[:1]), parent[:1]):
            raise ValueError('Zero reload mismatch')
    if count != 19456 or len(examples) != cfg['steps'] or torch.cuda.max_memory_allocated() > cfg['cap']:
        raise ValueError('Parameter, update or memory budget exceeded')
    return dict(zero=pin, count=count, gradient=norm, peak=torch.cuda.max_memory_allocated())


def fit(model, params, examples, reference):
    opt = torch.optim.AdamW(params.values(), lr=cfg['lr'], weight_decay=0.)
    order = list(range(len(examples)))
    random.Random(cfg['seed']).shuffle(order)
    steps = []
    for i in order:
        opt.zero_grad(set_to_none=True)
        loss = objective(scores(model, examples[i]), reference[i])
        norm = backward(params, loss)
        opt.step()
        if any(not p.isfinite().all() for p in params.values()):
            raise ValueError('Invalid parameter')
        steps.append(dict(index=i, loss=loss.item(), norm=norm))
    opt.zero_grad(set_to_none=True)
    return steps


def train(root, model, tok, batches, examples, binding, parent):
    start = time.perf_counter()
    folder = root/'candidate'
    folder.mkdir()
    torch.manual_seed(cfg['seed'])
    reference = evaluate(model, examples)
    check = preflight(model, examples, reference, folder)
    study.save(folder/'preflight.json', dict(binding=binding, **check))
    print('Preflight', check, flush=True)
    with attach(model) as params:
        restore(params, folder/'zero.pt', check['zero'])
        steps = fit(model, params, examples, reference)
        after = evaluate(model, examples)
        path = folder/'residual.pt'
        torch.save({k: p.detach().cpu() for k, p in params.items()}, path)
        adapter = audit.sha(path)
        print('Updates', len(steps), 'adapter', adapter, flush=True)
        prompts = {key: batches[key] for key in trial.EVAL}
        result = trial.measure(folder, tok, prompts, model)
    if not torch.equal(evaluate(model, examples), reference):
        raise ValueError('Rollback clock mismatch')
    rollback = trial.measure(folder, tok, {'rollback': batches['control']}, model)
    trial.same(folder, rollback, 'rollback', root/'parent', parent, 'control')
    audit.check_files()
    trial.checked(root, tok, binding['plan'])
    if audit.sha(Path(__file__)) != binding['trainer'] or audit.sha(path) != adapter:
        raise ValueError('Trial changed')
    study.save(root/'candidate.json', dict(binding=binding, **result, rollback=rollback, adapter=adapter,
               preflight=audit.sha(folder/'preflight.json'), before=reference.tolist(), after=after.tolist(),
               steps=steps, seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated()))
    print('Candidate', audit.sha(root/'candidate.json'))


def verify(root, tok, batches, examples, binding, parent, pin, replay):
    folder = root/'candidate'
    saved = audit.pinned_json(root/'candidate.json', pin)
    check = audit.pinned_json(folder/'preflight.json', saved['preflight'])
    if (binding != saved['binding'] or check['binding'] != binding or saved['peak'] > cfg['cap']
            or audit.sha(folder/'zero.pt') != check['zero'] or audit.sha(folder/'residual.pt') != saved['adapter']
            or sorted(s['index'] for s in saved['steps']) != list(range(cfg['steps']))):
        raise ValueError('Candidate mismatch')
    trial.measure(folder, tok, {k: batches[k] for k in trial.EVAL}, saved=saved)
    trial.measure(folder, tok, {'rollback': batches['control']}, saved=saved['rollback'])
    trial.same(folder, saved['rollback'], 'rollback', root/'parent', parent, 'control')
    if replay:
        model = trial.runner.load_model()
        if evaluate(model, examples).tolist() != saved['before']:
            raise ValueError('Fresh parent diverged')
        with attach(model) as params:
            restore(params, folder/'residual.pt', saved['adapter'])
            if evaluate(model, examples).tolist() != saved['after']:
                raise ValueError('Reloaded scores diverged')
            replayed = trial.measure(root, tok, dict(reload=batches['test0']), model)
        trial.same(root, replayed, 'reload', folder, saved, 'test0')
        study.save(root/'verified.json', dict(candidate=pin, **replayed, peak=torch.cuda.max_memory_allocated()))
        print('Verified', audit.sha(root/'verified.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('plan')
    parser.add_argument('parent')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', metavar='TRAINER_SHA')
    mode.add_argument('--reload', metavar='CANDIDATE_SHA')
    args = parser.parse_args()
    binding = dict(plan=args.plan, parent=args.parent, trainer=audit.sha(Path(__file__)))
    if args.train and args.train != binding['trainer']:
        raise ValueError('Unexpected training script')
    tok = trial.setup()
    batches, examples = trial.checked(args.root, tok, args.plan)
    parent = trial.baseline(args.root, tok, args.plan, batches, args.parent)
    if args.train:
        train(args.root, trial.runner.load_model(), tok, batches, examples, binding, parent)
    else:
        verify(args.root, tok, batches, examples, binding, parent, args.reload, True)
