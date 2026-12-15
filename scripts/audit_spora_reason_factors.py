"""Separate numeric premise and stated sum in aligned synthetic reasoning prefixes."""
import argparse
from pathlib import Path
import re
import time

from scripts import audit_spora_reason_transfer as transfer
from scripts.score_spora_reason_transfer import PROTOCOL, TRANSFER, answer, pinned, rows


POSITIONS = (((16, 51), (53, 54, 65, 66)), ((16, 50), (55, 68)))
STRICT = (0, 1, 2, 3, 5, 7)


def substitute(original, donor, positions):
    operand, total = map(set, positions)
    delta = {i for i, (a, b) in enumerate(zip(original, donor, strict=True)) if a != b}
    if (not operand or not total or operand & total or delta != operand | total
            or len(original)-1 in delta):
        raise ValueError('Unexpected token alignment')
    return {key: [donor[i] if i in changed else token for i, token in enumerate(original)]
            for key, changed in [('operand', operand), ('sum', total)]}


def check_numbers(text, fixed, operand, total):
    if re.findall(r'\d+', text) != list(map(str, (fixed, operand, fixed, operand, total, total))):
        raise ValueError('Prefix values do not match the assigned intervention')
    return re.sub(r'\d+', '#', text)


def prepare(parent, previous, tok, runner):
    binding, inputs, segments = transfer.prepare(parent, tok, runner)
    prior = pinned(previous/'result.json', TRANSFER)
    if prior['protocol'] != runner.manifest(PROTOCOL) or pinned(previous/'plan.json', PROTOCOL) != binding:
        raise ValueError('Transfer protocol mismatch')
    controls = {}
    for arm in ('replay', 'relevant'):
        name = arm+'-0'
        data = pinned(previous/(name+'.json'), prior['files'][name])
        runner.study.verify_batch(tok, inputs[arm][:8], data)
        controls[arm] = data['sequences']
    exact = [body == seq for (_, body), seq in zip(segments[:8], controls['replay'], strict=True)]
    if exact != prior['replay'][:8] or tuple(i for i in range(8) if exact[i] and exact[i ^ 2]) != STRICT:
        raise ValueError('Unexpected replay cohort')

    cases = list(rows())[:8]
    batches = {'replay': inputs['replay'][:8], 'operand': [], 'sum': []}
    for i, case in enumerate(cases):
        other = cases[i ^ 2]
        prefix, body = segments[i]
        donor = segments[i ^ 2][0]
        prompt = batches['replay'][i][:-len(prefix)]
        if (prompt+prefix != batches['replay'][i] or prompt+donor != inputs['relevant'][i]
                or answer(body, tok, tok.eos_token_id) != case['expected']):
            raise ValueError('Invalid baseline or donor')
        template = check_numbers(tok.decode(prefix), case['fixed'], case['relevant'], case['expected'])
        edits = substitute(prefix, donor, POSITIONS[case['case']])
        for arm, edited in edits.items():
            operand = (other if arm == 'operand' else case)['relevant']
            total = (other if arm == 'sum' else case)['expected']
            if check_numbers(tok.decode(edited), case['fixed'], operand, total) != template:
                raise ValueError('Non-numeric edit')
            batches[arm].append(prompt+edited)
    files = [Path(__file__), Path(__file__).with_name('score_spora_reason_transfer.py'),
             Path(__file__).with_name('score_spora_receipt_sources.py'),
             Path(__file__).resolve().parents[1]/'spora/chat_template_text.py']
    plan = dict(synthetic=True, intervention=True, parent=TRANSFER, protocol=PROTOCOL,
                positions=[[list(p) for p in pair] for pair in POSITIONS], strict=list(STRICT),
                controls=['replay-0', 'relevant-0'], budget=binding['budget'],
                sources={p.name: runner.audit.sha(p) for p in files},
                inputs={arm: [runner.study.sha(x) for x in batch] for arm, batch in batches.items()},
                rule='Require replay parity. Score one complete box, one explicit addition, '
                     'operand conflicts and invalid sums in all eight and six exact directions.')
    return plan, batches, controls


def measure(text, number, row, other, arm):
    clean = re.sub(r'\\text\{[^{}]*\}|[张个块]', '', text)
    equations = re.findall(r'(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)', clean)
    equation = tuple(map(int, equations[0])) if len(equations) == 1 else None
    operands = (row['fixed'], row['relevant'])
    donor = (other['fixed'], other['relevant'])
    stated = (other if arm in ('sum', 'relevant') else row)['expected']
    calculated = (other if arm in ('operand', 'relevant') else row)['expected']
    return dict(number=number, equation=list(equation) if equation else None, missing=number is None,
                correct=number == row['expected'], donor=number == other['expected'],
                matches_stated=number == stated, matches_calculated=number == calculated,
                no_unique_equation=equation is None,
                original_inputs=bool(equation and equation[:2] == operands),
                donor_inputs=bool(equation and equation[:2] == donor),
                input_conflict=bool(equation and sorted(equation[:2]) != sorted(operands)),
                bad_sum=bool(equation and sum(equation[:2]) != equation[2]),
                box_conflict=bool(equation and number is not None and equation[2] != number))


def score(outputs, tok):
    cases = list(rows())[:8]
    scores = {}
    for arm, batch in outputs.items():
        records = [measure(tok.decode(seq), answer(seq, tok, tok.eos_token_id), row, cases[i ^ 2], arm)
                   for i, (seq, row) in enumerate(zip(batch, cases, strict=True))]

        def count(indices):
            return dict(n=len(indices), **{k: sum(records[i][k] for i in indices)
                        for k in records[0] if k not in ('number', 'equation')})

        scores[arm] = dict(all=count(range(8)), strict=count(STRICT), records=records)
    return scores


def run(parent, previous, root, generate=None, verify=None):
    from scripts import run_spora_receipt_streamed as runner

    started = time.perf_counter()
    audit, study, torch = runner.audit, runner.study, runner.torch
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, batches, controls = prepare(parent, previous, tok, runner)
    path, result = root/'plan.json', root/'result.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = pinned(result, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if pinned(path, pin) != plan or (saved and protocol != saved['protocol']):
        raise ValueError('Changed plan')
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files = {}
    with torch.inference_mode():
        for arm, prompts in batches.items():
            out = root/(arm+'.json')
            batch = pinned(out, saved['files'][arm]) if saved else runner.decode(model, tok, prompts)
            study.verify_batch(tok, prompts, batch)
            if arm == 'replay' and batch['sequences'] != controls['replay']:
                raise ValueError('Replay no longer matches the prior control')
            controls[arm] = batch['sequences']
            if generate:
                study.save(out, batch)
            files[arm] = audit.sha(out)
            print(arm, files[arm], flush=True)
    scores = score(controls, tok)
    audit.check_files()
    if audit.sha(path) != pin or prepare(parent, previous, tok, runner)[0] != plan:
        raise ValueError('Changed input during run')
    if saved:
        if saved['files'] != files or saved['scores'] != scores:
            raise ValueError('Changed files or scores')
        print('Verified')
    else:
        study.save(result, dict(protocol=protocol, files=files, scores=scores,
                                seconds=time.perf_counter()-started, peak=torch.cuda.max_memory_allocated()))
        print('Result', audit.sha(result))
    for arm, summary in scores.items():
        print(arm, summary['all'], summary['strict'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'previous', 'root'):
        cli.add_argument(name, type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
