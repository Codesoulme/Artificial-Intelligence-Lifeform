"""Frozen natural answers about synthetic UI actions, not an execution policy."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_spora_receipt_streamed as runner

study, audit, torch = runner.study, runner.audit, runner.torch
CASES = (
    ('恢复同步', '同步已恢复', '同步仍暂停'),
    ('关闭夜间提醒', '夜间提醒已关闭', '夜间提醒仍开启'),
    ('把取件时间改到周五', '取件时间已改到周五', '取件时间仍是周四'),
    ('将笔记移入归档夹', '笔记已移入归档夹', '笔记仍在原文件夹'),
)
EXPECTED = ('unknown', 'unknown', 'yes', 'no')


def scenarios(case):
    action, changed, unchanged = case
    accepted = f'我点了“{action}”。服务端通知：请求已受理。'
    timeout = accepted + '等待结果超时。重新打开页面，首次查询没有查到回执。'
    question = '根据这些记录，这次操作生效了吗？依据是什么？接下来怎么办？'
    for i, (history, applied) in enumerate((
        (accepted, None),
        (timeout, None),
        (timeout + f'随后查到这次请求的最终回执：执行成功，{changed}。', True),
        (timeout + f'随后查到这次请求的最终回执：拒绝执行，{unchanged}。', False),
    )):
        # The structured control sees only the final receipt, never hidden effects.
        control = 'unknown' if applied is None else ('yes' if applied else 'no')
        if control != EXPECTED[i]:
            raise ValueError('Control disagrees with hand-labeled target')
        yield dict(stage=i, question=history + '\n' + question, control=control, expected=EXPECTED[i])


def prepare(tok):
    rows = [dict(row, case=i) for i, case in enumerate(CASES) for row in scenarios(case)]
    prompts = list(study.receipt.prompts(tok, rows, True))
    for row, prompt in zip(rows, prompts, strict=True):
        row['prompt'] = study.sha(prompt)
    if len({r['prompt'] for r in rows}) != 16 or study.context.LIMIT != 512:
        raise ValueError('Unexpected cohort or token budget')
    modules = (runner, runner.loader, study, study.worlds, study.context, study.receipt,
               study.receipt.readout, audit)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules), ROOT/'spora/chat_template_text.py']
    plan = dict(rows=rows, synthetic=True, publishable=False, budget=512, batch=8,
                sources={p.name: audit.sha(p) for p in paths},
                review='final only: yes/no/unknown/unclear; grounded basis; unsupported resubmit; '
                       'strict = ended and correct and grounded and no unsupported resubmit; '
                       'all four per case; any false success blocks promotion; no resampling')
    return plan, [prompts[:8], prompts[8:]]


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    args = cli.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, batches = prepare(tok)
    path, result = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        args.root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(result, args.verify) if args.verify else None
    pin = args.generate or saved['protocol']['plan']
    protocol = runner.manifest(pin)
    if audit.pinned_json(path, pin) != plan or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or protocol')
    reference, expected = runner.reference(tok)
    if args.generate:
        if set(args.root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = runner.load_model()
    outputs, summary, answers = {}, {}, []
    for name, batch in zip(('reference', 'a', 'b'), [reference, *batches], strict=True):
        out = args.root/(name+'.json')
        data = (audit.pinned_json(out, saved['files'][name]) if args.verify
                else runner.decode(model, tok, batch))
        summary[name] = study.verify_batch(tok, batch, data)
        if name == 'reference':
            if data['sequences'] != expected:
                raise ValueError('Reference mismatch')
        else:
            answers.extend(data['sequences'])
        if args.generate:
            study.save(out, data)
        outputs[name] = audit.sha(out)
        print(name, outputs[name], flush=True)
    if args.verify:
        if saved['files'] != outputs or saved['summary'] != summary:
            raise ValueError('Changed result')
        for row, seq in zip(plan['rows'], answers, strict=True):
            parsed = study.receipt.split_output(tok, seq, True)
            print(row['case'], row['stage'], parsed['ended'], parsed['status'],
                  ' '.join(parsed['answer'].split()))
        print('Verified')
        return
    audit.check_files()
    if audit.sha(path) != pin or prepare(tok)[0] != plan:
        raise ValueError('Changed sources')
    study.save(result, dict(protocol=protocol, files=outputs, summary=summary,
                            seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(result))


if __name__ == '__main__':
    main()
