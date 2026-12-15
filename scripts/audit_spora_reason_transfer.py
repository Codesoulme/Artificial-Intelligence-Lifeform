"""Replay or exchange recorded synthetic reasoning prefixes while holding user input fixed."""
import argparse
from pathlib import Path
import time

from scripts.score_spora_evidence_pairs import PLAN, RESULT, pinned, rows


ARMS = {'replay': 0, 'relevant': 2, 'irrelevant': 1}


def split_prefix(sequence, close, eos):
    if (sequence.count(close) != 1 or sequence.count(eos) != 1 or sequence[-1] != eos
            or sequence[0] == close or sequence[-2] == close):
        raise ValueError('Expected one complete source with a nonempty body')
    end = sequence.index(close) + 1
    return sequence[:end], sequence[end:]


def design(prompts, segments):
    if len(prompts) != 16 or len(segments) != 16:
        raise ValueError('Incomplete source cohort')
    return {name: [prompt + segments[i ^ offset][0] for i, prompt in enumerate(prompts)]
            for name, offset in ARMS.items()}


def prepare(parent, tok, runner):
    result, plan = pinned(parent/'result.json', RESULT), pinned(parent/'plan.json', PLAN)
    audit, study = runner.audit, runner.study
    prompts = list(study.receipt.prompts(tok, list(rows()), True))
    if (plan['rows'] != list(rows()) or plan['prompts'] != [study.sha(p) for p in prompts]
            or result['protocol'] != runner.manifest(PLAN)
            or plan['weights'] != runner.loader.WEIGHT_SHA or study.context.LIMIT != plan['budget']):
        raise ValueError('Changed source protocol')
    close, = tok.encode('</think>', add_special_tokens=False)
    segments = []
    for start, name in ((0, 'a'), (8, 'b')):
        saved = pinned(parent/(name+'.json'), result['files'][name])
        if study.verify_batch(tok, prompts[start:start+8], saved) != result['summary'][name]:
            raise ValueError('Changed source generation')
        segments.extend(split_prefix(seq, close, tok.eos_token_id) for seq in saved['sequences'])
    inputs = design(prompts, segments)
    modules = (runner, runner.loader, study, study.worlds, study.context, study.receipt,
               study.receipt.readout, audit)
    paths = [Path(m.__file__) for m in modules]
    if any(audit.sha(p) != plan['sources'][p.name] for p in paths):
        raise ValueError('Source dependency changed')
    paths.extend([Path(__file__), Path(__file__).with_name('score_spora_evidence_pairs.py'),
                  Path(__file__).with_name('audit_spora_evidence_pairs.py')])
    binding = dict(synthetic=True, intervention=True, parent=RESULT, plan=PLAN,
                   rule='Record replay exactness, final boxed number, recipient vs donor, '
                        'unchanged prefixes, equal lengths, truncations. No resampling.',
                   source={p.name: audit.sha(p) for p in paths}, budget=study.context.LIMIT,
                   arms=ARMS, inputs={k: [study.sha(p) for p in v] for k, v in inputs.items()})
    return binding, inputs, segments


def run(parent, root, generate=None, verify=None):
    from scripts import run_spora_receipt_streamed as runner
    started = time.perf_counter()
    audit, study, torch = runner.audit, runner.study, runner.torch
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False)
    binding, inputs, segments = prepare(parent, tok, runner)
    path, result = root / 'plan.json', root / 'result.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, binding)
        print('Plan', audit.sha(path))
        return
    saved = pinned(result, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if pinned(path, pin) != binding or (saved and saved['protocol'] != protocol):
        raise ValueError('Transfer plan changed')
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Expected fresh transfer plan')
        model = runner.load_model()
    files, replay = {}, []
    with torch.inference_mode():
        for arm, prompts in inputs.items():
            for start in (0, 8):
                name = f'{arm}-{start}'
                out, batch = root/(name+'.json'), prompts[start:start+8]
                data = pinned(out, saved['files'][name]) if saved else runner.decode(model, tok, batch)
                study.verify_batch(tok, batch, data)
                if arm == 'replay':
                    replay.extend(seq == segments[start+i][1] for i, seq in enumerate(data['sequences']))
                if generate:
                    study.save(out, data)
                files[name] = audit.sha(out)
                print(name, files[name], flush=True)
            if arm == 'replay':
                print('Exact body replay', sum(replay), '/', len(replay), flush=True)
                if not any(replay):
                    raise ValueError('No exact controls')
    audit.check_files()
    if prepare(parent, tok, runner)[0] != binding or audit.sha(path) != pin:
        raise ValueError('Changed source during run')
    if saved:
        if saved['files'] != files or saved['replay'] != replay:
            raise ValueError('Changed replay or files')
        print('Verified')
        return
    study.save(result, dict(protocol=protocol, files=files, replay=replay,
                            seconds=time.perf_counter()-started, peak=torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
