"""Seal new synthetic grids and run frozen natural-answer controls."""
import argparse
from pathlib import Path
import time

from scripts import spora_receipt_pairs as pairs
from spora import research_lowrank_residual as residual

cross, audit, study = pairs.cross, pairs.audit, pairs.study
runner, torch = cross.runner, cross.torch
CONFIG = dict(layer=23, projections=['q_proj', 'v_proj'], rank=4, alpha=4, seed=161226,
              lr=0.0003, beta=0.2, steps=32, clip=1., optimizer='AdamW; decay=0',
              loss='softplus(-beta*((positive-negative)-(parent_positive-parent_negative))); '
                   'summed clock log probabilities; one shuffled pass, batch one pair',
              cap=3560*1024**2, budget=512, batch=8)
EVAL = ('test0', 'test1', 'control')


def prepare(tok, folder):
    if study.context.LIMIT != CONFIG['budget'] or runner.CAP != CONFIG['cap']:
        raise ValueError('Resource policy drift')
    groups, sources = pairs.dataset(folder)
    batches, examples = pairs.encode(tok, groups)
    modules = [pairs, cross, cross.prior, pairs.flow, runner, runner.loader, study, study.worlds,
               study.context, study.receipt, study.receipt.readout, audit, residual,
               cross.prior.research_ui_delivery, cross.prior.research_revision_ledger,
               cross.prior.generative_ui_session]
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files.extend(runner.ROOT/p for p in ['spora/chat_template_text.py', 'spora/generation_trace.py',
                 'spora/research_receipt_view.py', 'scripts/audit_spora_ui_reference.py'])
    plan = dict(model=audit.WEIGHT_SHA, synthetic=True, publishable=False, config=CONFIG,
                rows=groups, sources=sources, inputs=study.sha(batches), examples=study.sha(examples),
                code={f.name: audit.sha(f) for f in files}, old=pairs.PIN,
                review='Complete observed body, unique correct time and no unsupported claims. '
                       'Require more strict own pairs than parent AND mapped support, no decline in '
                       'strict unrelated pairs, no increase in pending new-time claims or truncations, '
                       'no lost control pass. No retry, one candidate only. Replay control after unload '
                       'and first held-out batch after independent reload. Never promote automatically.')
    return plan, batches, examples


def setup():
    torch.set_num_threads(2)
    audit.check_files()
    return audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True,
                                                           trust_remote_code=False)


def checked(root, tok, pin):
    plan, batches, examples = prepare(tok, root/'source')
    if plan != audit.pinned_json(root/'plan.json', pin):
        raise ValueError('Plan drift')
    return batches, examples


@torch.inference_mode()
def measure(root, tok, prompts, model=None, saved=None):
    files, summary = {}, {}
    for name, batch in prompts.items():
        dest = root/(name+'.json')
        data = audit.pinned_json(dest, saved['files'][name]) if saved else runner.decode(model, tok, batch)
        summary[name] = study.verify_batch(tok, batch, data)
        if not saved:
            study.save(dest, data)
        files[name] = audit.sha(dest)
        print(name, 'ended', sum(r['ended'] for r in summary[name]), flush=True)
    if saved and (summary != saved['summary'] or files != saved['files']):
        raise ValueError('Changed outputs')
    return dict(files=files, summary=summary)


def same(root, results, name, other, other_results, key):
    def get(folder, result, group):
        return audit.pinned_json(folder/(group+'.json'), result['files'][group])
    if get(root, results, name) != get(other, other_results, key):
        raise ValueError('Replay mismatch: '+name)


def baseline(root, tok, pin, batches, verify=None):
    start = time.perf_counter()
    protocol = runner.manifest(pin)
    saved = audit.pinned_json(root/'parent.json', verify) if verify else None
    if saved and saved['protocol'] != protocol:
        raise ValueError('Protocol changed')
    reference, old = runner.reference(tok)
    folder = root/'parent'
    if not saved:
        folder.mkdir()
    model = None if saved else runner.load_model()
    prompts = dict(reference=reference, **{k: batches[k] for k in (*EVAL, 'support')})
    result = measure(folder, tok, prompts, model, saved)
    if audit.pinned_json(folder/'reference.json', result['files']['reference'])['sequences'] != old:
        raise ValueError('Frozen reference diverged')
    if not saved:
        audit.check_files()
        checked(root, tok, pin)
        study.save(root/'parent.json', dict(**result, protocol=protocol, seconds=time.perf_counter()-start,
                                            peak=torch.cuda.max_memory_allocated()))
        print('Parent', audit.sha(root/'parent.json'))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--plan')
    args = cli.parse_args()
    tokenizer = setup()
    if args.plan:
        prompts, _ = checked(args.root, tokenizer, args.plan)
        baseline(args.root, tokenizer, args.plan, prompts)
    else:
        args.root.mkdir(exist_ok=False)
        pairs.collect(args.root/'source')
        study.save(args.root/'plan.json', prepare(tokenizer, args.root/'source')[0])
        print('Plan', audit.sha(args.root/'plan.json'))
