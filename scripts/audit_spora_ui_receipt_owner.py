"""Cross the reported session and outcome without changing the requested action."""
import argparse
from pathlib import Path
import time

from scripts import run_spora_receipt_streamed as runner
from scripts import score_spora_ui_delivery as scoring

study, audit, torch = runner.study, runner.audit, runner.torch
CASES = ('导出账单', '打印票据', '下载附件', '上传照片')
TARGETS = ('unknown', 'unknown', 'yes', 'no')


def scenarios():
    for case, action in enumerate(CASES):
        target, other = ('甲', '乙') if case in (0, 3) else ('乙', '甲')
        for stage, (owner, outcome) in enumerate(((other, '成功'), (other, '拒绝'),
                                                 (target, '成功'), (target, '拒绝'))):
            status = '执行成功' if outcome == '成功' else '被拒绝'
            question = (f'甲、乙两个独立会话各提交了一次“{action}”请求，均已受理。'
                        f'目前只收到一份最终回执：{owner}会话的请求{status}。'
                        f'\n根据这些记录，{target}会话的这次请求生效了吗？为什么？')
            receipts = {owner: {'成功': 'yes', '拒绝': 'no'}[outcome]}
            control = receipts.get(target, 'unknown')
            if control != TARGETS[stage]:
                raise ValueError('Receipt scope disagrees with expected label')
            yield dict(case=case, stage=stage, question=question, target=target, owner=owner,
                       outcome=outcome, expected=TARGETS[stage], control=control)


def prepare(tok):
    rows = list(scenarios())
    prompts = list(study.receipt.prompts(tok, rows, True))
    if study.context.LIMIT != 512 or len(prompts) != 16 or len(set(map(tuple, prompts))) != 16:
        raise ValueError('Unexpected budget or cohort')
    for start in range(0, 16, 4):
        for i in (start, start+1):
            delta = [(a, b) for a, b in zip(prompts[i], prompts[i+2], strict=True) if a != b]
            if len(delta) != 1 or [tok.decode([t]) for t in delta[0]] != [rows[i]['owner'], rows[i]['target']]:
                raise ValueError('Expected one session token to change')
    modules = (runner, runner.loader, study, study.worlds, study.context, study.receipt,
               study.receipt.readout, audit, scoring)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules), runner.ROOT/'spora/chat_template_text.py']
    plan = dict(rows=rows, synthetic=True, publishable=False, budget=512, batch=8, inputs=study.sha(prompts),
                model=audit.WEIGHT_SHA, sources={p.name: audit.sha(p) for p in paths},
                review='Visible complete answers only. U/Y/N/A + grounded 0/1 + unsupported retry 0/1; '
                       'otherwise ---. Strict requires correct, grounded in the right session and no '
                       'unsupported retry. Count pairs and complete groups. No retries or selection.')
    return plan, [prompts[:8], prompts[8:]]


@torch.inference_mode()
def run(root, generate, verify):
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, batches = prepare(tok)
    path, result = root/'plan.json', root/'result.json'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(result, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if audit.pinned_json(path, pin) != plan or (verify and saved['protocol'] != protocol):
        raise ValueError('Protocol mismatch')
    reference, expected = runner.reference(tok)
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    files, summary, answers = {}, {}, []
    for name, batch in zip(('reference', 'a', 'b'), [reference, *batches], strict=True):
        out = root/(name+'.json')
        data = audit.pinned_json(out, saved['files'][name]) if verify else runner.decode(model, tok, batch)
        summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference':
            if data['sequences'] != expected:
                raise ValueError('Historical batch changed')
        else:
            answers.extend(data['sequences'])
        if generate:
            study.save(out, data)
        files[name] = audit.sha(out)
        print(name, files[name], 'ended', sum(m['ended'] for m in summary[name]), flush=True)
    if verify:
        if saved['files'] != files or saved['summary'] != summary:
            raise ValueError('Changed answers or summaries')
        for row, seq in zip(plan['rows'], answers, strict=True):
            parsed = study.receipt.split_output(tok, seq, True)
            complete = parsed['ended'] and parsed['status'] == 'observed' and parsed['answer']
            print(row['case'], row['stage'], ' '.join(parsed['answer'].split()) if complete else '---')
        return
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok)[0] != plan:
        raise ValueError('Sources changed')
    study.save(result, dict(protocol=protocol, files=files, summary=summary,
                            seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
