"""Paired synthetic evidence tests, with no student update or runtime changes."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_context as context

audit, prior, torch = context.audit, context.prior, context.torch
# Item, unit, field, recorded pair, query, two hypotheses, observed hypothesis if counted.
CASES = (
    ('窗帘', '幅', '款号', (7, 2), 'total', ((3, 5), (4, 8)), 0),
    ('画架', '个', '', (9, 4), 'gap', ((6, 3), (2, 8)), 1),
    ('枕套', '只', '色号', (5, 5), 'gap', ((3, 7), (8, 6)), 0),
    ('笔筒', '个', '', (2, 6), 'total', ((4, 7), (3, 1)), 1),
    ('地垫', '块', '', (8, 8), 'gap', ((4, 1), (7, 2)), 0),
    ('胸针', '枚', '款号', (6, 4), 'total', ((1, 2), (5, 7)), 1),
    ('腰带', '条', '', (3, 7), 'total', ((5, 4), (8, 6)), 0),
    ('浴巾', '条', '色号', (8, 3), 'gap', ((7, 4), (2, 6)), 1),
)
ARMS = ('missing', 'counted', 'legacy', 'missing_examples', 'counted_examples')
V1_RESULT = '1d88e47455ca643d3aea3e0ed2ba5a6ab73256359086c0dd9c50643b4abc2af2'
V1_SCRIPT = 'ad79de7772f68eea9b69c2f9ba4027eeb26c97b1b9d402cf628bcbcefb62ce22'


def possible(task, worlds, observed):
    if (task not in ('total', 'gap') or len(worlds) != 2 or
            any(len(w) != 2 or any(type(x) is not int or x <= 0 for x in w) for w in worlds)):
        raise ValueError('Invalid hypothetical counts')
    return {a+b if task == 'total' else abs(a-b) for a, b in worlds
            if observed is None or (a, b) == observed}


def pair(item, unit, field, digits, task, worlds, actual):
    if type(actual) is not int or actual not in (0, 1):
        raise ValueError('Invalid count selection')
    counts = worlds[actual]
    answers = possible(task, worlds, None)
    known = possible(task, worlds, counts)
    if len(answers) != 2 or len(known) != 1 or answers & possible(task, (digits, digits), None):
        raise ValueError('Witnesses must separate outcomes from each other and the distractor')
    a, b = digits
    record = (f'领用单上，昨天领走的{item}的{field}为{a}，今天领走的{item}的{field}为{b}。' if field else
              f'{item}领用单有一栏没有标题和单位，昨天填的是{a}，今天填的是{b}。')
    question = (f'两天合计领走多少{unit}{item}？' if task == 'total' else
                f'两天领走的{item}数量相差多少{unit}？')
    counted = f'实际清点记录：昨天领走{counts[0]}{unit}，今天领走{counts[1]}{unit}。'
    missing, full = record+question, record+counted+question
    alternatives = '；'.join(f'{label}：昨天{x}{unit}、今天{y}{unit}'
                            for label, (x, y) in zip('甲乙', worlds, strict=True))
    note = f'以下仅是假设，并非新记录。{alternatives}。哪些假设与原记录相容？请据原记录回答原问题。'
    texts = dict(missing=missing, counted=full, legacy=missing+prior.NOTES[0 if field else 2],
                 missing_examples=missing+note, counted_examples=full+note)
    return texts, dict(witnesses=sorted(answers), counted=next(iter(known)), actual=actual)


def prepare(tok):
    if (len({row[0] for row in CASES}) != 8 or
            len(Counter((bool(row[2]), row[4], row[-1]) for row in CASES)) != 8 or len(CASES) != 8):
        raise ValueError('Unbalanced pairs')
    pairs, labels = zip(*(pair(*row) for row in CASES))
    inputs = {arm: prior.prompts(tok, [p[arm] for p in pairs]) for arm in ARMS}
    sources = {Path(m.__file__).name: audit.sha(Path(m.__file__))
               for m in (context, prior, prior.receipt, audit)}
    bound = dict(script=audit.sha(Path(__file__)), sources=sources, model=audit.WEIGHT_SHA,
                 inputs=audit.digest(audit.canonical(inputs).encode('utf-8')), labels=list(labels),
                 limit=context.LIMIT, native=True, synthetic=True, publishable=False)
    return bound, inputs


def inspect(tok, sequences):
    if len(sequences) != len(CASES):
        raise ValueError('Incomplete batch')
    size = len(tok)
    summary = []
    for seq in sequences:
        if (not isinstance(seq, list) or not 1 <= len(seq) <= context.LIMIT or
                any(type(t) is not int or not 0 <= t < size for t in seq) or
                tok.eos_token_id in seq[:-1] or (len(seq) < context.LIMIT and seq[-1] != tok.eos_token_id)):
            raise ValueError('Invalid sequence')
        parsed = prior.receipt.split_output(tok, seq, True)
        summary.append(dict(length=len(seq), ended=parsed['ended'], status=parsed['status'],
                            body=bool(parsed['answer'].strip())))
    return summary


def check_design(obj, bound, pin):
    # Only the original pinned run predates the vocabulary lookup optimization.
    expected = dict(bound, script=V1_SCRIPT) if pin == V1_RESULT else bound
    if obj['bindings'] != expected or set(obj['files']) != set(ARMS):
        raise ValueError('Changed experimental design')


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--verify', metavar='SHA256')
    cli.add_argument('--answers', action='store_true')
    args = cli.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    bound, inputs = prepare(tok)
    result = args.root/'result.json'
    save = prior.receipt.readout.short.save
    if args.verify:
        obj = audit.pinned_json(result, args.verify)
        check_design(obj, bound, args.verify)
    else:
        args.root.mkdir(exist_ok=False)
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    summary, files = {}, {}
    for arm, prompts in inputs.items():
        path = args.root/(arm+'.json')
        print(arm, flush=True)
        if args.verify:
            sequences = audit.pinned_json(path, obj['files'][arm])
        else:
            sequences = context.generate(model, tok, prompts, None, [context.scope.OFF]*len(prompts))
            save(path, sequences)
            files[arm] = audit.sha(path)
        summary[arm] = inspect(tok, sequences)
        for i, row in enumerate(summary[arm]):
            if args.answers:
                answer = prior.receipt.split_output(tok, sequences[i], True)['answer']
                print(i, row['length'], row['ended'], row['status'], ' '.join(answer.split()))
        print('unfinished', [i for i, r in enumerate(summary[arm]) if not r['ended']], flush=True)
    if args.verify:
        if obj['summary'] != summary:
            raise ValueError('Summary mismatch')
        print('Verified inputs, witness labels, raw sequences and boundaries; no semantic grading.')
    else:
        audit.check_files()
        if prepare(tok)[0] != bound:
            raise ValueError('Inputs changed during generation')
        save(result, dict(bindings=bound, files=files, summary=summary,
                          seconds=time.perf_counter()-start, peak=torch.cuda.max_memory_allocated()))
        print(audit.sha(result))


if __name__ == '__main__':
    main()
